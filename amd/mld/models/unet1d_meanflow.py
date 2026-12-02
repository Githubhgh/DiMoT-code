"""DisCoRD-style 1D conv U-Net as a drop-in AMD denoiser for the MeanFlow / AlphaFlow sampler (2026-11-13).

Backbone follows the official DisCoRD Unet1DforFlowDecoder (configs/config_model.yaml: dim 512, dim_mults (1, 2),
c_proj_dim 256, one ResNet block per level, no attention, dropout 0, RMSNorm + SiLU, FiLM time conditioning,
concatenation of the frame-aligned latent condition with the input motion). Changes needed for our setting:
  * two times (t_end = t, t_start = r) for MeanFlow: t and r get separate sinusoidal MLPs whose outputs are summed
    (plus a linear omega embedding, so CFG-scale-conditioned recipes still run);
  * the condition is the frame-aligned output of our DisCoRD projector (last `cond_frames` tokens of
    encoder_hidden_states, [B, 300, 768]); any preceding text tokens are ignored, as in DisCoRD (no text input);
  * arbitrary sequence length: the condition is cropped / edge-padded to the motion length, the sequence is
    edge-padded to a multiple of 2 ** (levels - 1) and cropped back;
  * sequence length / key-padding mask is not used inside the network (same as DisCoRD); the loss mask handles padding.
Interface = MldDenoiser.forward (returns a 1-tuple (u,)).
"""
import math

import torch
import torch.nn.functional as F
from torch import nn


class _RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.g = nn.Parameter(torch.ones(1, dim, 1))

    def forward(self, x):
        return F.normalize(x, dim=1) * self.g * (x.shape[1] ** 0.5)


class _SinusoidalPosEmb(nn.Module):
    def __init__(self, dim, theta=10000):
        super().__init__()
        self.dim, self.theta = dim, theta

    def forward(self, x):
        half = self.dim // 2
        emb = math.log(self.theta) / (half - 1)
        emb = torch.exp(torch.arange(half, device=x.device, dtype=x.dtype) * -emb)
        emb = x[:, None] * emb[None, :]
        return torch.cat((emb.sin(), emb.cos()), dim=-1)


class _Block(nn.Module):
    def __init__(self, dim, dim_out, dropout=0.0):
        super().__init__()
        self.proj = nn.Conv1d(dim, dim_out, 3, padding=1)
        self.norm = _RMSNorm(dim_out)
        self.act = nn.SiLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, x, scale_shift=None):
        x = self.norm(self.proj(x))
        if scale_shift is not None:
            scale, shift = scale_shift
            x = x * (scale + 1) + shift
        return self.dropout(self.act(x))


class _ResnetBlock(nn.Module):
    def __init__(self, dim, dim_out, time_emb_dim, dropout=0.0):
        super().__init__()
        self.mlp = nn.Sequential(nn.SiLU(), nn.Linear(time_emb_dim, dim_out * 2))
        self.block1 = _Block(dim, dim_out, dropout=dropout)
        self.block2 = _Block(dim_out, dim_out)
        self.res_conv = nn.Conv1d(dim, dim_out, 1) if dim != dim_out else nn.Identity()

    def forward(self, x, time_emb):
        scale_shift = self.mlp(time_emb).unsqueeze(-1).chunk(2, dim=1)
        h = self.block2(self.block1(x, scale_shift=scale_shift))
        return h + self.res_conv(x)


def _upsample(dim, dim_out):
    return nn.Sequential(nn.Upsample(scale_factor=2, mode='nearest'), nn.Conv1d(dim, dim_out, 3, padding=1))


class UnetMeanFlowDenoiser(nn.Module):
    def __init__(self, nfeats=524, unet_dim=512, dim_mults=(1, 2), cond_dim=768, c_proj_dim=256, cond_frames=300,
                 unet_dropout=0.0, **unused):
        super().__init__()
        self.nfeats, self.cond_frames = int(nfeats), int(cond_frames)
        dim = int(unet_dim)
        dims = [dim, *[dim * int(m) for m in dim_mults]]
        in_out = list(zip(dims[:-1], dims[1:]))
        self.levels = len(in_out)
        self.cond_proj = nn.Conv1d(int(cond_dim), int(c_proj_dim), 1)
        self.init_proj = nn.Conv1d(self.nfeats + int(c_proj_dim), dim, 1)
        time_dim = dim * 4

        def time_mlp():
            return nn.Sequential(_SinusoidalPosEmb(dim), nn.Linear(dim, time_dim), nn.GELU(), nn.Linear(time_dim, time_dim))

        # timesteps are in [0, 1]; scale by 1000 like the MldDenoiser time projection (DisCoRD uses raw t in [0, 1])
        self.t_mlp, self.r_mlp = time_mlp(), time_mlp()
        self.omega_proj = nn.Linear(1, time_dim)
        nn.init.zeros_(self.omega_proj.weight); nn.init.zeros_(self.omega_proj.bias)
        self.downs, self.ups = nn.ModuleList(), nn.ModuleList()
        for i, (d_in, d_out) in enumerate(in_out):
            last = i >= self.levels - 1
            self.downs.append(nn.ModuleList([
                _ResnetBlock(d_in, d_in, time_dim, unet_dropout),
                nn.Conv1d(d_in, d_out, 4, 2, 1) if not last else nn.Conv1d(d_in, d_out, 3, padding=1)]))
        mid = dims[-1]
        self.mid_block1 = _ResnetBlock(mid, mid, time_dim, unet_dropout)
        self.mid_block2 = _ResnetBlock(mid, mid, time_dim, unet_dropout)
        for i, (d_in, d_out) in enumerate(reversed(in_out)):
            last = i == self.levels - 1
            self.ups.append(nn.ModuleList([
                _ResnetBlock(d_out + d_in, d_out, time_dim, unet_dropout),
                _upsample(d_out, d_in) if not last else nn.Conv1d(d_out, d_in, 3, padding=1)]))
        self.final_res_block = _ResnetBlock(dim * 2, dim, time_dim, unet_dropout)
        self.final_conv = nn.Conv1d(dim, self.nfeats, 1)

    @staticmethod
    def _vec(v, bs, ref, default):
        if v is None:
            v = torch.full((bs,), float(default), device=ref.device, dtype=ref.dtype)
        if not torch.is_tensor(v):
            v = torch.tensor(v, device=ref.device, dtype=ref.dtype)
        v = v.to(device=ref.device, dtype=ref.dtype).reshape(-1)
        return v.expand(bs).clone() if v.numel() == 1 else v

    def forward(self, sample, timestep=None, encoder_hidden_states=None, t_start=None, t_end=None, omega=None,
                return_velocity=False, lengths=None, timestep_cond=None, controlnet_cond=None, controlnet_residuals=None):
        if return_velocity:
            raise NotImplementedError("UnetMeanFlowDenoiser has no auxiliary velocity head")
        bs, T, _ = sample.shape
        t = self._vec(t_end if t_end is not None else timestep, bs, sample, 0.0)
        r = self._vec(t_start if t_start is not None else t, bs, sample, 0.0)
        w = self._vec(omega, bs, sample, 1.0)
        temb = self.t_mlp(t * 1000.0) + self.r_mlp(r * 1000.0) + self.omega_proj(w[:, None] - 1.0)
        c = encoder_hidden_states[:, -self.cond_frames:]
        if c.shape[1] >= T:
            c = c[:, :T]
        else:
            c = torch.cat([c, c[:, -1:].expand(-1, T - c.shape[1], -1)], 1)
        mult = 2 ** (self.levels - 1)
        Tp = (T + mult - 1) // mult * mult
        x = torch.cat([sample, c], -1).transpose(1, 2)  # [B, nfeats + cond_dim, T]
        if Tp != T:
            x = F.pad(x, (0, Tp - T), mode='replicate')
        x = self.init_proj(torch.cat([x[:, :self.nfeats], self.cond_proj(x[:, self.nfeats:])], 1))
        res = x.clone()
        h = []
        for block, down in self.downs:
            x = block(x, temb)
            h.append(x)
            x = down(x)
        x = self.mid_block2(self.mid_block1(x, temb), temb)
        for block, up in self.ups:
            x = block(torch.cat((x, h.pop()), 1), temb)
            x = up(x)
        x = self.final_conv(self.final_res_block(torch.cat((x, res), 1), temb))
        return (x[:, :, :T].transpose(1, 2),)
