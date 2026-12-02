"""Text-to-motion evaluation on the InterHuman test set (InterCLIP evaluator of InterGen).

Protocol: every full batch of 32 test clips (1088 clips), one generated sample per text (REPS=1), generated motion
compared WITHOUT any smoothing; the latent flow gets L + 1 frames, the AMD decoder the clip length L. Seeds are fixed per
batch, so the numbers are deterministic for a given checkpoint and GPU stack.

Reports FID, R-precision top-1/2/3 (32-sample pools), MM distance and Diversity (300 pairs).

Usage (cwd = amd/):
    python eval_t2m.py --cfg configs/stage3_sdl25.yaml --ckpt ../checkpoints/amd_sdl25_e1399.ckpt --out ../experiments/eval/sdl25_e1399.json
"""
import argparse
import json
import os
import random

import numpy as np
import torch


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cfg', required=True)
    ap.add_argument('--ckpt', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--reps', type=int, default=1, help='independent repetitions (different seeds); reported numbers use 1')
    ap.add_argument('--text_cfg', type=float, default=None, help='latent-flow text CFG scale (default: config, 3.0)')
    ap.add_argument('--len_cfg', type=float, default=1.25, help='latent-flow length CFG scale (1 = off)')
    ap.add_argument('--latent_flow', default=None, help='latent-flow checkpoint replacing the one in the config (e.g. a CSA latent flow)')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    import dimot_infer
    model, data = dimot_infer.build(a.cfg, a.ckpt, text_cfg=a.text_cfg, len_cfg=a.len_cfg,
                                    out_dir=os.path.dirname(os.path.abspath(a.out)), latent_flow=a.latent_flow)
    from mld.Interhuman import ih_collate
    from mld.data.utils import lengths_to_mask
    from mld.models.metrics import calculate_activation_statistics_np, calculate_diversity_np, calculate_frechet_distance_np

    eh, nh = model.eval_helper, model.norm_helper
    ds = data.test_dataset
    n = len(ds)
    per_rep = []
    for rep in range(a.reps):
        txt, gt, emb = [], [], []
        with torch.no_grad():
            for start in range(0, n - n % 32, 32):
                random.seed(rep * 10 ** 6 + start); np.random.seed(rep * 10 ** 6 + start)
                b = ih_collate([ds[i] for i in range(start, start + 32)])
                L = [int(l) for l in b['length']]; L1 = [l + 1 for l in L]
                torch.manual_seed(rep * 10 ** 6 + start); torch.cuda.manual_seed_all(rep * 10 ** 6 + start)
                x = nh.normalize(b['motion'].cuda().float())
                gen, _ = dimot_infer.generate(model, b['text'], L, num_frames=x.shape[1], nfeats=x.shape[2])
                m = lengths_to_mask(torch.tensor(L1), device=x.device).unsqueeze(-1).float()
                te, me = eh.compute_embeddings(nh.denormalize(x * m), b['text'], L)
                txt.append(te.cpu().numpy()); gt.append(me.cpu().numpy())
                emb.append(eh.compute_motion_embedding(nh.denormalize(gen * m), b['text'], L).cpu().numpy())
                print('BATCH', rep, start, flush=True)
        mu_g, cov_g = calculate_activation_statistics_np(np.concatenate(gt))
        e = np.concatenate(emb)
        mu, cov = calculate_activation_statistics_np(e)
        rk = [(((tb[:, None] - mb[None]) ** 2).sum(-1).argsort(1) == np.arange(len(tb))[:, None]).argmax(1) for tb, mb in zip(txt, emb)]
        rk = np.concatenate(rk)
        np.random.seed(rep)
        per_rep.append(dict(
            FID=float(calculate_frechet_distance_np(mu_g, cov_g, mu, cov)),
            R_top1=float(np.mean(rk < 1)), R_top2=float(np.mean(rk < 2)), R_top3=float(np.mean(rk < 3)),
            MM_dist=float(np.mean(np.concatenate([np.linalg.norm(tb - mb, axis=1) for tb, mb in zip(txt, emb)]))),
            Diversity=float(calculate_diversity_np(e, 300))))
        print('REP', rep, json.dumps({k: round(v, 4) for k, v in per_rep[-1].items()}), flush=True)
    summary = {k: float(np.mean([r[k] for r in per_rep])) for k in per_rep[0]}
    json.dump(dict(cfg=a.cfg, ckpt=a.ckpt, latent_flow=os.path.abspath(a.latent_flow) if a.latent_flow else None, epoch=getattr(model, 'loaded_epoch', None), text_cfg=float(model.guidance_scale),
                   len_cfg=a.len_cfg, evaluated_samples=n - n % 32, reps=a.reps, summary=summary, per_rep=per_rep),
              open(a.out, 'w'), indent=1)
    print('SUMMARY', json.dumps({k: round(v, 4) for k, v in summary.items()}), flush=True)


if __name__ == '__main__':
    main()
