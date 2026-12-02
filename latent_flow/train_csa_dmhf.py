"""CSA (DMHF), phase A: train an encoder adapter z = A(E(x)) with the frozen latent flow as critic.

loss = recon + ramp * (DM_W * L_DM + HF_W * L_HF)
  L_DM  distribution matching: g = (zhat_fake - zhat_real) / mean|z - zhat_real|, fake = critic copy trained online on z.
  L_HF  log band-energy error of the decoded motion vs ground truth, 1-15 Hz.
A phase-B (CSA latent flow) checkpoint can be the critic of the next round; its adapter initialises A.

Usage (cwd = latent_flow/): python train_csa_dmhf.py --out ../experiments/csa_dmhf/A [--critic_ckpt <ckpt>]
"""
import argparse
import copy
import functools
import json
import logging
import os
import random
import sys
import time

os.environ.update({'JOINT_PERSON': 'False', 'VAE_ALIGN': 'False', 'vis': 'skele', 'VAE_FT': 'False', 'mld_current_epoch': '0',
                   'stage': 'diffusion', 'LEN_CFG_W': '1'})
ap = argparse.ArgumentParser()
ap.add_argument('--out', required=True)
ap.add_argument('--cfg', default='configs/sl05.yaml', help='config of the critic latent flow')
ap.add_argument('--critic_ckpt', default='../checkpoints/latent_flow_sl05_e499.ckpt',
                help='frozen critic latent flow (contains the frozen VAE); may be a CSA latent flow of the previous round')
ap.add_argument('--init_adapter', default=None, help='initial adapter (.pt or CSA latent-flow ckpt); default: the adapter inside '
                                                       '--critic_ckpt if it has one, else zero-init (identity)')
ap.add_argument('--epochs', type=int, default=300)
ap.add_argument('--bs', type=int, default=128)
ap.add_argument('--lr', type=float, default=1e-4)
ap.add_argument('--warmup', type=int, default=60, help='epochs of linear ramp for the DM and HF terms')
ap.add_argument('--dm_w', type=float, default=1.0)
ap.add_argument('--hf_w', type=float, default=0.01)
ap.add_argument('--fake_lr', type=float, default=2e-5)
ap.add_argument('--fake_steps', type=int, default=1, help='fake-flow updates per adapter step')
ap.add_argument('--t_min', type=float, default=0.02)
ap.add_argument('--t_max', type=float, default=0.98)
ap.add_argument('--eval_every', type=int, default=25)
ap.add_argument('--seed', type=int, default=1234)
ap.add_argument('--debug', action='store_true', help='smoke test: 20 batches per epoch, 2 epochs, one eval batch')
args = ap.parse_args()
if args.debug:
    args.epochs = min(args.epochs, 2); args.eval_every = 1
os.environ['MLD'] = ''  # debug runs use the normal splits (train_debug.txt is optional), capped at 20 batches
sys.argv = ['train_csa_dmhf.py', '--cfg', args.cfg, '--batch_size', str(args.bs), '--nodebug']

import numpy as np
import torch
import torch.nn.functional as F
torch.load = functools.partial(torch.load, weights_only=False)  # the checkpoints store OmegaConf objects; load trusted files only
from mld.utils.config import parse_args
from mld.data.base import get_datasets
from mld.models.model_utils import get_model
from mld.data.utils import lengths_to_mask
from mld.models.csa_adapter import ResidualMLPAdapter, adapter_state_from, ADAPTER_PREFIX
import mld.models.metrics as _mm
_mm.run_visualization_hook = lambda *a, **k: None  # no video rendering in this encoder stage

FPS, HF_BANDS = 30.0, ((1, 3), (3, 6), (6, 10), (10, 15.01))
HF_GROUPS = [(o + a, o + b) for o in (0, 262) for a, b in ((0, 66), (66, 132), (132, 258))]  # pos / vel / rot6d per person
os.makedirs(os.path.join(args.out, 'adapters'), exist_ok=True)
LOG = open(os.path.join(args.out, 'metrics.jsonl'), 'a')
wb = None


def log(d):
    d = {k: (float(v) if isinstance(v, (torch.Tensor, np.floating)) else v) for k, v in d.items()}
    LOG.write(json.dumps(d) + '\n'); LOG.flush()
    if wb is not None:
        wb.log(d, step=d.get('step'))


def gpu_hold(why):
    keep = float(os.environ.get('GPU_RESERVE_FREE_GB', '-1'))
    if keep < 0 or not torch.cuda.is_available():
        return
    free, total = torch.cuda.mem_get_info(); n = int(free - keep * 2 ** 30)
    if n > 2 * 2 ** 30:
        x = torch.empty(n, dtype=torch.uint8, device='cuda'); del x  # no empty_cache(): the caching allocator keeps the block
        print(f'GPU reserve ({why}): +{n / 2 ** 30:.1f} GB, {keep:.0f} GB left free of {total / 2 ** 30:.0f} GB', flush=True)


# ---------------------------------------------------------------- losses
def split_components(m):  # per person: 22x3 positions, 22x3 velocities, 21x6 rot6d, 4 foot contacts
    out = []
    for s in (slice(0, 262), slice(262, 524)):
        x = m[..., s]
        out.append((x[..., 66:132], x[..., 132:258], x[..., 258:262]))
    return [torch.cat([out[0][i], out[1][i]], -1) for i in range(3)]


def recon_loss(rst, ref, lengths):
    mask = lengths_to_mask(torch.tensor(lengths), ref.device)[:, :ref.shape[1]].unsqueeze(-1).float()
    rst, ref = rst[:, :mask.shape[1]] * mask, ref[:, :mask.shape[1]] * mask
    l = F.smooth_l1_loss(rst, ref)
    for a, b in zip(split_components(rst), split_components(ref)):
        l = l + F.smooth_l1_loss(a, b)
    return l


def band_energy(x, lengths):
    """x [B,T,524] normalized features. Hann window over the valid frames, mean removed. Returns [B, 6 groups, 4 bands]."""
    B, T, _ = x.shape; t = torch.arange(T, device=x.device, dtype=x.dtype)[None]
    Lt = torch.tensor(lengths, device=x.device, dtype=x.dtype)[:, None].clamp(max=T)
    valid = (t < Lt).to(x.dtype); w = (0.5 - 0.5 * torch.cos(2 * np.pi * t / (Lt - 1).clamp(min=1))) * valid
    mu = (x * valid[..., None]).sum(1, keepdim=True) / Lt.clamp(min=1)[..., None]
    X = torch.fft.rfft((x - mu) * w[..., None], n=T, dim=1); P = X.real.pow(2) + X.imag.pow(2)
    f = torch.fft.rfftfreq(T, d=1.0 / FPS).to(x.device); norm = w.pow(2).sum(1)[:, None].clamp_min(1e-8)  # clips of <= 2 frames have an all-zero window
    out = []
    for a, b in HF_GROUPS:
        pg = P[..., a:b].sum(-1)
        out.append(torch.stack([pg[:, (f >= lo) & (f < hi)].sum(1) for lo, hi in HF_BANDS], -1) / norm)
    return torch.stack(out, 1)


def hf_loss(rst, ref, lengths):
    T = min(rst.shape[1], ref.shape[1]); er, eg = band_energy(rst[:, :T].float(), lengths), band_energy(ref[:, :T].float(), lengths)
    d = 1e-4 * eg.mean(0, keepdim=True).detach() + 1e-12
    return (torch.log(er + d) - torch.log(eg + d)).pow(2).mean()


# ---------------------------------------------------------------- model
cfg = parse_args()
cfg.TRAIN.BATCH_SIZE = args.bs
cfg.FOLDER_EXP = os.path.join(args.out, 'work'); os.makedirs(cfg.FOLDER_EXP, exist_ok=True)
logging.basicConfig(level=logging.WARNING)
random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
dm = get_datasets(cfg, logger=logging.getLogger('csa'))[0]
model = get_model(cfg, dm)
sd = torch.load(args.critic_ckpt, map_location='cpu')['state_dict']
critic_adapter = {k[len(ADAPTER_PREFIX):]: v for k, v in sd.items() if k.startswith(ADAPTER_PREFIX)}
model.load_state_dict({k: v for k, v in sd.items() if not k.startswith(ADAPTER_PREFIX)}); del sd
model = model.cuda().eval()
for p in model.parameters():
    p.requires_grad_(False)
dev = torch.device('cuda')
adapter = ResidualMLPAdapter().to(dev)
if args.init_adapter:
    init = adapter_state_from(args.init_adapter)
    if init is None:
        raise ValueError(f'--init_adapter {args.init_adapter} contains no CSA adapter weights')
else:
    init = critic_adapter or None
if init:
    adapter.load_state_dict(init)
print(f"adapter init: {args.init_adapter or ('adapter inside the critic checkpoint' if critic_adapter else 'zero (identity)')}", flush=True)
opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=1e-4)
fake = copy.deepcopy(model.denoiser).to(dev)
for p_ in fake.parameters():
    p_.requires_grad_(True)
opt_fake = torch.optim.AdamW(fake.parameters(), lr=args.fake_lr, weight_decay=0.0)


@torch.no_grad()
def text_emb(texts):
    return model.text_encoder(list(texts))


def encode(feats, lengths, use_mean=False):
    """Returns z_post [B,16,64] = adapter applied to each person's 32 channels (same draw for both)."""
    zs = []
    for s in (slice(0, 262), slice(262, 524)):
        z, dist = model.vae.encode(feats[..., s], lengths)
        zs.append(adapter(dist.loc.permute(1, 0, 2) if use_mean else z))
    return torch.cat(zs, -1)


def decode(z, lengths):
    return model.vae_helper.decode_motion(z, lengths)


def zhat(net, xt, t, te, L1):
    return xt + (1 - t).view(-1, 1, 1) * net(sample=xt, timestep=t, timestep_cond=None, encoder_hidden_states=te, lengths=L1)[0]


def dm_step(z, texts, lengths):
    """Fake-flow update(s) on sg(z), then the DM surrogate loss for the adapter. Returns (loss, fake loss, rms of g)."""
    L1 = [int(l) + 1 for l in lengths]; te = text_emb(texts); zd = z.detach(); lf = 0.
    fake.train()
    for _ in range(args.fake_steps):
        e2 = torch.randn_like(zd); t2 = torch.rand(zd.shape[0], device=dev)
        x2 = model.flow_scheduler.compute_xt(x0=e2, x1=zd, t=t2)
        l = (fake(sample=x2, timestep=t2, timestep_cond=None, encoder_hidden_states=te, lengths=L1)[0] - (zd - e2)).pow(2).mean()
        opt_fake.zero_grad(set_to_none=True); l.backward(); opt_fake.step(); lf += l.item() / args.fake_steps
    fake.eval()
    eps = torch.randn_like(zd); t = args.t_min + (args.t_max - args.t_min) * torch.rand(zd.shape[0], device=dev)
    xt = model.flow_scheduler.compute_xt(x0=eps, x1=zd, t=t)
    with torch.no_grad():
        zr, zf = zhat(model.denoiser, xt, t, te, L1), zhat(fake, xt, t, te, L1)
        g = (zf - zr) / (zd - zr).abs().mean(dim=(1, 2), keepdim=True).clamp_min(1e-4)
    return 0.5 * F.mse_loss(z, (z - g).detach()), lf, g.pow(2).mean().sqrt().item()


@torch.no_grad()
def recon_eval():
    """Built-in InterHuman metrics of the adapted VAE path D(A(E(x))) on the test split (posterior draw, adapter in eval mode)."""
    adapter.eval(); model.metrics.reset()
    for b in dm.val_dataloader():
        texts, lengths = b['text'], [int(i) + 1 for i in b['length']]
        b = {k: (v.to(dev) if torch.is_tensor(v) else v) for k, v in b.items()}
        motions = model.norm_helper.normalize(b['motion'])
        feats = decode(encode(motions, lengths), lengths)
        jr, jf = model.feats2joints(feats), model.feats2joints(motions)
        rs = model.eval_helper.postprocess_eval_results(motions=model.norm_helper.denormalize(motions), feats_rst=model.norm_helper.denormalize(feats),
                                                        joints_ref=jf, joints_rst=jr, texts=texts, batch_texts=b['text'], lengths=lengths,
                                                        batch_lengths=b['length'], is_mm=False, mm_num_repeats=1)
        model.metrics.reset_batch_flag(); model.metrics.update(rs, b, dataset_name='interhuman')
        if args.debug:
            break
    md = model.metrics.compute(sanity_flag=False); model.metrics.reset(); adapter.train()
    keep = ('FID', 'R_precision_top_1', 'R_precision_top_3', 'MPJPE', 'ACCEL')
    return {f'recon/{k}': (v.item() if hasattr(v, 'item') else v) for k, v in md.items() if k in keep}


# ---------------------------------------------------------------- train
if os.environ.get('WANDB_MODE') in ('online', 'offline'):  # W&B only when requested explicitly
    import wandb
    wb = wandb.init(project=cfg.LOGGER.WANDB.get('PROJECT', 'DiMoT'), name="csa_dmhf_" + "_".join(os.path.normpath(os.path.abspath(args.out)).split(os.sep)[-2:]),
                    dir=args.out, config=vars(args))
start_ep, step = 0, 0
last = os.path.join(args.out, 'last.pt')
# identity of this run; a different critic / init / recipe in an existing output directory must not silently resume it
RUN_ID = {'critic_ckpt': os.path.realpath(args.critic_ckpt), 'init_adapter': os.path.realpath(args.init_adapter) if args.init_adapter else None,
          'cfg': os.path.realpath(args.cfg), **{k: getattr(args, k) for k in ('bs', 'lr', 'warmup', 'dm_w', 'hf_w', 'fake_lr', 'fake_steps',
                                                                               't_min', 't_max', 'seed', 'debug')}}
if os.path.exists(last):  # resume this run (adapter, fake flow, both optimizers)
    s = torch.load(last, map_location='cpu')
    if s.get('run_id') != RUN_ID:
        raise SystemExit(f'{last} belongs to a different run:\n  saved   {s.get("run_id")}\n  current {RUN_ID}\nuse a new --out directory')
    adapter.load_state_dict(s['adapter']); opt.load_state_dict(s['opt']); fake.load_state_dict(s['fake']); opt_fake.load_state_dict(s['opt_fake'])
    start_ep, step = s['epoch'] + 1, s['step']
    print(f'resumed from {last}: epoch {start_ep}', flush=True)
loader = dm.train_dataloader()
warm = args.warmup * len(loader)
gpu_hold('start')
if start_ep == 0:
    log({'epoch': -1, 'step': 0, **recon_eval()})
for ep in range(start_ep, args.epochs):
    gpu_hold(f'epoch {ep}'); adapter.train(); t0 = time.time()
    acc = {'loss/rec': 0., 'loss/dm': 0., 'loss/hf': 0., 'loss/fake': 0., 'dm/g_rms': 0., 'n': 0}
    for bi, b in enumerate(loader):
        if args.debug and bi >= 20:
            break
        feats = model.norm_helper.normalize(b['motion'].to(dev)); L = [int(l) for l in b['length']]
        z = encode(feats, L); xr = decode(z, L)
        ramp = min(1.0, step / warm) if warm > 0 else 1.0
        lr_, lh = recon_loss(xr, feats, L), hf_loss(xr, feats, L)
        ld, lf, gn = dm_step(z, b['text'], L)
        loss = lr_ + ramp * (args.dm_w * ld + args.hf_w * lh)
        opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); step += 1
        for k, v in (('loss/rec', lr_.item()), ('loss/dm', ld.item()), ('loss/hf', lh.item()), ('loss/fake', lf), ('dm/g_rms', gn)):
            acc[k] += v
        acc['n'] += 1
    n = max(acc.pop('n'), 1)
    rec = {**{k: v / n for k, v in acc.items()}, 'epoch': ep, 'step': step, 'ramp': ramp, 'sec_per_epoch': time.time() - t0}
    if (ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs:
        rec.update(recon_eval())
        torch.save(adapter.state_dict(), os.path.join(args.out, 'adapters', f'e{ep}.pt'))
    log(rec); print(json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in rec.items()}), flush=True)
    torch.save({'adapter': adapter.state_dict(), 'opt': opt.state_dict(), 'fake': fake.state_dict(), 'opt_fake': opt_fake.state_dict(),
                'epoch': ep, 'step': step, 'run_id': RUN_ID}, last + '.tmp')
    os.replace(last + '.tmp', last)
print('done', flush=True)
