"""Generate two-person motion from text with DiMoT (latent flow SL05 + one-step AMD decoder SDL25).

Usage (cwd = amd/):
    python sample.py --cfg configs/stage3_sdl25.yaml --ckpt ../checkpoints/amd_sdl25_e1399.ckpt \
        --text "Two people greet each other and shake hands." --length 120 --num_samples 2 --out ../experiments/samples/demo.npz
    python sample.py ... --prompts prompts.txt          # one "<length>|<text>" per line

Output npz: texts [N], lengths [N], features [N, T, 524] (denormalized InterHuman features: per person 262 dims =
22 joint positions, velocities, 21 x rot6d, 4 foot contacts) and joints [N, T, 44, 3] (person 1 = joints 0-21,
person 2 = 22-43), padded to 300 frames; frames >= length are zero. 30 fps.
"""
import argparse
import os

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--text', default=None)
    ap.add_argument('--length', type=int, default=120, help='number of frames (30 fps, 16-299)')
    ap.add_argument('--prompts', default=None, help='text file, one "<length>|<text>" per line')
    ap.add_argument('--num_samples', type=int, default=1, help='samples per prompt')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--text_cfg', type=float, default=None, help='latent-flow text CFG scale (default: config, 3.0)')
    ap.add_argument('--len_cfg', type=float, default=1.25, help='latent-flow length CFG scale (1 = off)')
    ap.add_argument('--latent_flow', default=None, help='latent-flow checkpoint replacing the one in the config (e.g. a CSA latent flow)')
    ap.add_argument('--batch_size', type=int, default=32)
    a = ap.parse_args()
    if (a.text is None) == (a.prompts is None):
        ap.error('give exactly one of --text / --prompts')
    items = [(a.length, a.text)] if a.text is not None else \
        [(int(l), t.strip()) for l, t in (ln.split('|', 1) for ln in open(a.prompts, encoding='utf-8') if ln.strip())]
    items = [it for it in items for _ in range(a.num_samples)]
    for l, _ in items:
        if not 16 <= l <= 299:
            raise ValueError(f'length {l} outside the training range 16-299')
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    import dimot_infer
    model, _ = dimot_infer.build(a.cfg, a.ckpt, text_cfg=a.text_cfg, len_cfg=a.len_cfg,
                                 out_dir=os.path.dirname(os.path.abspath(a.out)), latent_flow=a.latent_flow)
    nh = model.norm_helper
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)
    feats, joints = [], []
    for s in range(0, len(items), a.batch_size):
        chunk = items[s:s + a.batch_size]
        gen, _ = dimot_infer.generate(model, [t for _, t in chunk], [l for l, _ in chunk])
        f = nh.denormalize(gen)
        j = model.feats2joints(gen).float()  # feats2joints takes normalized features
        for i, (l, _) in enumerate(chunk):
            f[i, l:] = 0; j[i, l:] = 0
        feats.append(f.float().cpu().numpy()); joints.append(j.cpu().numpy())
        print(f'generated {min(s + a.batch_size, len(items))}/{len(items)}', flush=True)
    np.savez(a.out, texts=np.array([t for _, t in items]), lengths=np.array([l for l, _ in items]),
             features=np.concatenate(feats), joints=np.concatenate(joints))
    print('saved', a.out)


if __name__ == '__main__':
    main()
