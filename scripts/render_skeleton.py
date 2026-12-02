"""Render two-person skeleton videos (H.264 MP4) from the output of amd/sample.py.

Input: the .npz written by amd/sample.py (keys joints [N, T, 44, 3] in metres, y up, 30 fps; lengths [N]; texts [N]).
Output: one MP4 per sample, <out_dir>/<stem>_<i>.mp4. See docs/RENDER.md.

Usage:
    python scripts/render_skeleton.py experiments/samples/demo.npz --out_dir experiments/renders
"""
import argparse
import os
import textwrap

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import imageio.v2 as imageio

# 22-joint InterHuman / HumanML3D skeleton: pelvis-legs, spine-head, arms
CHAINS = [[0, 2, 5, 8, 11], [0, 1, 4, 7, 10], [0, 3, 6, 9, 12, 15], [9, 14, 17, 19, 21], [9, 13, 16, 18, 20]]
COLORS = ('#257de0', '#f47230')  # person 1, person 2


def render(joints, length, text, path, fps=30, size=480, elev=20, azim=-60):
    """joints [T, 44, 3] (y up). Writes an H.264 MP4 of the first `length` frames."""
    j = joints[:length].reshape(length, 2, 22, 3)
    x, y, z = j[..., 0], j[..., 2], j[..., 1]  # plot with z up
    c = np.array([(x.min() + x.max()) / 2, (y.min() + y.max()) / 2]); r = max(np.ptp(x), np.ptp(y), 1.0) / 2 + 0.3
    zh = max(z.max() + 0.1, 1.9)
    fig = plt.figure(figsize=(size / 100, size / 100), dpi=100)
    ax = fig.add_subplot(111, projection='3d'); fig.subplots_adjust(0, 0, 1, 0.92)
    title = '\n'.join(textwrap.wrap(str(text), 60)[:3])
    with imageio.get_writer(path, fps=fps, codec='libx264', pixelformat='yuv420p', macro_block_size=8,
                            ffmpeg_params=['-crf', '20']) as w:
        for t in range(length):
            ax.cla()
            ax.set_xlim(c[0] - r, c[0] + r); ax.set_ylim(c[1] - r, c[1] + r); ax.set_zlim(0, zh)
            ax.view_init(elev=elev, azim=azim); ax.set_box_aspect((2 * r, 2 * r, zh), zoom=1.6); ax.set_axis_off()
            gx, gy = np.meshgrid(np.linspace(c[0] - r, c[0] + r, 2), np.linspace(c[1] - r, c[1] + r, 2))
            ax.plot_surface(gx, gy, np.zeros_like(gx), color='#d9d9d9', alpha=0.4, linewidth=0)
            for p in range(2):
                for ch in CHAINS:
                    ax.plot(x[t, p, ch], y[t, p, ch], z[t, p, ch], color=COLORS[p], linewidth=2.5)
            ax.set_title(f'{title}\nframe {t + 1}/{length}', fontsize=8)
            fig.canvas.draw()
            w.append_data(np.asarray(fig.canvas.buffer_rgba())[..., :3])
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('npz', help='output of amd/sample.py')
    ap.add_argument('--out_dir', default='experiments/renders')
    ap.add_argument('--index', type=int, nargs='*', default=None, help='samples to render (default: all)')
    ap.add_argument('--fps', type=int, default=30)
    ap.add_argument('--size', type=int, default=480, help='frame width = height in pixels')
    a = ap.parse_args()
    d = np.load(a.npz, allow_pickle=False)
    joints, lengths, texts = d['joints'], d['lengths'], d['texts']
    os.makedirs(a.out_dir, exist_ok=True)
    stem = os.path.splitext(os.path.basename(a.npz))[0]
    for i in (a.index if a.index else range(len(joints))):
        path = os.path.join(a.out_dir, f'{stem}_{i}.mp4')
        render(joints[i], int(lengths[i]), texts[i], path, fps=a.fps, size=a.size)
        print('wrote', path, flush=True)


if __name__ == '__main__':
    main()
