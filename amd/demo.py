"""Interactive demo: type a sentence, get a two-person motion video.

Usage (cwd = amd/):
    python demo.py                                   # then type: <text>   or   <text> | <frames>
    python demo.py --text "Two people hug." --length 150
"""
import argparse
import os
import sys

import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'scripts'))
from render_skeleton import render  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', default='configs/stage3_sdl25.yaml')
    ap.add_argument('--ckpt', default='../checkpoints/amd_sdl25_e1399.ckpt')
    ap.add_argument('--latent_flow', default='../checkpoints/csa_dmhf_latent_flow_e474.ckpt')
    ap.add_argument('--text', default=None, help='one prompt, then exit')
    ap.add_argument('--length', type=int, default=120, help='frames (30 fps, 16-299)')
    ap.add_argument('--out_dir', default='../experiments/demo')
    ap.add_argument('--seed', type=int, default=0)
    a = ap.parse_args()
    os.makedirs(a.out_dir, exist_ok=True)

    import dimot_infer
    model, _ = dimot_infer.build(a.cfg, a.ckpt, latent_flow=a.latent_flow, out_dir=a.out_dir)
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed)

    def run(text, length, i):
        if not 16 <= length <= 299:
            print('length must be 16-299'); return
        gen, _ = dimot_infer.generate(model, [text], [length])
        joints = model.feats2joints(gen).float().cpu().numpy()[0]
        path = os.path.join(a.out_dir, f'demo_{i:03d}.mp4')
        render(joints, length, text, path)
        print('saved', os.path.abspath(path), flush=True)

    if a.text:
        run(a.text, a.length, 0); return
    i = len([f for f in os.listdir(a.out_dir) if f.startswith('demo_')])
    while True:
        try:
            line = input('text (| frames) > ').strip()
        except EOFError:
            break
        if not line:
            continue
        text, _, n = line.partition('|')
        run(text.strip(), int(n) if n.strip() else a.length, i); i += 1


if __name__ == '__main__':
    main()
