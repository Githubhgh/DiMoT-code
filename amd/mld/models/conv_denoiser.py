"""Small 1D-convolutional denoiser for the residfix4 'refine' target (AMD/ConvDenoiser).

Sees ONLY the frozen AMD's one-step output (no z, no text): it can remove frame-wise noise / local artefacts but
cannot re-learn a decoder from the latent. Output = correction added to the input. Last layer is zero-initialised
so training starts from the identity (output == AMD sample).
"""
import torch
from torch import nn


class _Block(nn.Module):
    def __init__(self, channels, dilation, groups=32):
        super().__init__()
        self.n1 = nn.GroupNorm(groups, channels)
        self.c1 = nn.Conv1d(channels, channels, 3, padding=dilation, dilation=dilation)
        self.n2 = nn.GroupNorm(groups, channels)
        self.c2 = nn.Conv1d(channels, channels, 3, padding=1)
        self.act = nn.SiLU()

    def forward(self, x, mask):
        h = self.c1(self.act(self.n1(x))) * mask
        h = self.c2(self.act(self.n2(h))) * mask
        return x + h


class ConvDenoiser(nn.Module):
    def __init__(self, feat_dim=524, channels=512, dilations=(1, 2, 4, 8, 1, 2, 4, 8)):
        super().__init__()
        self.inp = nn.Conv1d(feat_dim, channels, 3, padding=1)
        self.blocks = nn.ModuleList([_Block(channels, d) for d in dilations])
        self.norm = nn.GroupNorm(32, channels)
        self.out = nn.Conv1d(channels, feat_dim, 3, padding=1)
        nn.init.zeros_(self.out.weight)
        nn.init.zeros_(self.out.bias)

    def forward(self, sample, mask):
        """sample [B, T, F] (already zero outside the mask), mask [B, T, 1] bool/float -> correction [B, T, F]."""
        m = mask.to(sample.dtype).transpose(1, 2)
        h = self.inp(sample.transpose(1, 2)) * m
        for block in self.blocks:
            h = block(h, m)
        return (self.out(torch.nn.functional.silu(self.norm(h))) * m).transpose(1, 2)
