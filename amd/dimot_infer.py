"""DiMoT inference: text + frame count -> latent flow (SL05, frame-count conditioned) -> one-step AMD decoder (SDL25).

Shared by sample.py and eval_t2m.py. The call order below (latent text encoder, latent sampling, decoder text encoder,
decoder noise, one-step decode) is the order of the formal evaluation, so a fixed torch seed reproduces it exactly.

Length convention: the latent flow is conditioned on L + 1 frames (as trained); the AMD decoder runs with the clip
length L (its training length).
"""
import os
import sys
import random

import numpy as np
import torch


def build(config, ckpt, text_cfg=None, len_cfg=1.25, batch_size=32, out_dir='../experiments/eval', latent_flow=None,
          latent_flow_cfg=os.path.join(os.path.dirname(os.path.abspath(__file__)), 'configs', 'latent_flow_sl05.yaml')):
    """Build the model from an AMD config + checkpoint. Returns (model, datamodule).
    latent_flow: optional latent-flow checkpoint that replaces DISCORD.PRETRAINED_LATENT_DIFF of the config (e.g. a CSA latent
    flow from scripts/train_csa_dmhf.sh; its csa_adapter.* weights are not needed for generation and are ignored)."""
    if latent_flow:
        import tempfile
        from omegaconf import OmegaConf
        lf = torch.load(latent_flow, map_location='cpu', weights_only=False)
        lf = lf.get('state_dict', lf) if isinstance(lf, dict) else {}
        for pre in ('denoiser.', 'text_encoder.'):  # the AMD loader would silently keep randomly initialised / copied weights
            if not any(k.startswith(pre) for k in lf):
                raise ValueError(f'{latent_flow} is not a latent-flow checkpoint (no {pre}* weights)')
        del lf
        c = OmegaConf.load(config)
        c.DISCORD.PRETRAINED_LATENT_DIFF = os.path.abspath(latent_flow); c.DISCORD.PRETRAINED_LATENT_DIFF_CONFIG = latent_flow_cfg
        os.makedirs(out_dir, exist_ok=True)
        with tempfile.NamedTemporaryFile('w', suffix='.yaml', prefix='config_latent_flow_', dir=out_dir, delete=False) as f:
            config = f.name  # unique per process: concurrent runs in one directory cannot read each other's override
        try:
            OmegaConf.save(c, config)
        except Exception:
            os.remove(config); raise
    os.environ.update({'JOINT_PERSON': 'False', 'vis': 'skele', 'VAE_FT': 'False', 'mld_current_epoch': '0', 'MLD': '',
                       'stage': 'diffusion',
                       'LATENT_KEEP': '1',       # keep the latent flow loaded from DISCORD.PRETRAINED_LATENT_DIFF
                       'LATENT_OWN_TEXT': '1',   # the latent flow uses its own (separately trained) text encoder
                       'LEN_CFG_W': str(len_cfg)})  # length classifier-free guidance of the latent flow (1 = off)
    sys.argv = ['train_ILD.py', '--cfg', config, '--batch_size', str(batch_size), '--nodebug']
    import logging
    from mld.utils.config import parse_args
    from mld.data.base import get_datasets
    from mld.models.model_utils import get_model

    try:
        cfg = parse_args()
    finally:
        if latent_flow:
            os.remove(config)  # the temporary override is read (or failed) here; never leave it behind
    cfg.FOLDER_EXP = os.path.join(out_dir, 'work')
    os.makedirs(cfg.FOLDER_EXP, exist_ok=True)
    logging.basicConfig(level=logging.WARNING)
    random.seed(0); np.random.seed(0); torch.manual_seed(0)
    data = get_datasets(cfg, logger=logging.getLogger('dimot'))[0]
    model = get_model(cfg, data)
    sd = torch.load(ckpt, map_location='cpu', weights_only=False)
    model.load_state_dict(sd['state_dict'])
    model.loaded_epoch = sd.get('epoch')
    del sd
    model = model.cuda().eval()
    hold = float(os.environ.get('GPU_RESERVE_HOLD_GB', '0'))  # optional: keep this many GB in this process's CUDA cache
    if hold > 0:
        n = int(hold * 2 ** 30 - torch.cuda.memory_reserved())
        if n > 0:
            x = torch.empty(n, dtype=torch.uint8, device='cuda'); del x  # no empty_cache(): the cache keeps the block
    if model.residual_target or getattr(model, 'refine_target', False) or getattr(model, 'deterministic_decoder', False) \
            or getattr(model.denoiser, 'anchor_inject_on', False):
        raise ValueError('dimot_infer supports the released full-target one-step AMD only')
    if text_cfg is not None:
        model.guidance_scale = float(text_cfg)
    return model, data


@torch.no_grad()
def generate(model, texts, lengths, num_frames=300, nfeats=524):
    """texts: list[str]; lengths: list[int] clip lengths L (frames, 30 fps).
    num_frames: padded time axis (the decoder's key-padding mask is built for MAX_FRAMES = 300). Returns normalized features [B, T, 524]
    (frames >= L are zero) and the generated latent z."""
    from mld.data.utils import lengths_to_mask
    from mld.models.flow import pad_v_like_x

    bsz = len(texts)
    L1 = [int(l) + 1 for l in lengths]
    T = int(num_frames)
    dev = next(model.parameters()).device
    te_frozen = model.text_encoder_frozen([""] * bsz + list(texts))
    z = model.latent_sampler.reverse_sample(
        encoder_hidden_states=te_frozen, latent_dim=(model.latent_dim[0], model.latent_dim[-1] * 2),
        num_steps=model.num_steps, method=model.flow_method, cfg_scale=model.guidance_scale, lengths=L1)
    text_emb = model.text_encoder(list(texts))
    sampler = model.sampler
    shape = (bsz, T, nfeats)
    if getattr(sampler, 'noise_tau', 0.0):  # temporally correlated (OU) decoder noise
        eps = sampler._noise_like(torch.empty(shape, device=dev))
    else:
        eps = torch.randn(shape, device=dev) * float(getattr(sampler, 'noise_scale', 1.0))
    om = sampler._expand_condition_scalar(model.meanflow_inference_omega, bsz, dev, eps.dtype, sampler.inference_omega)
    lens = [int(l) for l in lengths]
    mm = lengths_to_mask(torch.tensor(lens), device=dev).unsqueeze(-1).float()
    if mm.shape[1] < T:
        mm = torch.cat([mm, mm.new_zeros(bsz, T - mm.shape[1], 1)], 1)
    cond = torch.cat([text_emb, model.discord_projector(z)], dim=1)
    t = torch.full((bsz,), 1.0, device=dev)
    r = torch.full((bsz,), 0.0, device=dev)
    u = sampler._model_forward(sample=eps, t_end=t, t_start=r, encoder_hidden_states=cond, lengths=lens, omega=om)
    out = (eps - pad_v_like_x(t - r, eps) * u) * mm
    return out, z
