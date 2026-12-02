# Rendering

`scripts/render_skeleton.py` renders the `.npz` from `amd/sample.py` as skeleton videos (one MP4 per sample; CPU only).

```bash
python scripts/render_skeleton.py experiments/samples/demo.npz --out_dir experiments/renders [--index 0 1] [--fps 30] [--size 480]
```

Input: `joints` `[N, T, 44, 3]` (metres, y up; person 1 = joints 0–21, person 2 = 22–43), `lengths` `[N]`, `texts` `[N]`.
