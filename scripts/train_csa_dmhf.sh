#!/bin/bash
# CSA (DMHF): adapter (300 epochs) -> gate (reconstruction FID < 0.2) -> latent flow from scratch (800 epochs).
# Usage: bash scripts/train_csa_dmhf.sh [round_name] [critic_ckpt] [debug]   (critic: previous round's latent flow for iteration)
set -euo pipefail
name=csa_dmhf_r1; critic=../checkpoints/latent_flow_sl05_e499.ckpt; mode=train
for a in "$@"; do
  case $a in
    debug) mode=debug ;;
    -*) echo "unknown option $a" >&2; exit 2 ;;
    *.ckpt) critic=$(realpath "$a") ;;
    *.*|*/*) echo "unexpected argument $a (critic must be a .ckpt; round name must be a plain name)" >&2; exit 2 ;;
    *) name=$a ;;
  esac
done
resume=${RESUME_CKPT:-none}; [ "$resume" != none ] && resume=$(realpath "$resume")
cd "$(dirname "$0")/../latent_flow"
out=../experiments/$name; [ $mode = debug ] && out=${out}_debug
dbg=(); [ $mode = debug ] && dbg=(--debug)
python train_csa_dmhf.py --out "$out/A" --critic_ckpt "$critic" "${dbg[@]}"
last=$(python - "$out/A" <<'PY'
import json, sys, os
L = [json.loads(l) for l in open(os.path.join(sys.argv[1], 'metrics.jsonl'))]
ev = [d for d in L if any(k.startswith('recon/') for k in d) and d['epoch'] >= 0]   # FID is absent in debug runs (one eval batch)
print(ev[-1]['epoch'], ev[-1].get('recon/FID', 'nan'))
PY
)
ep=${last% *}; fid=${last#* }
echo "phase A last epoch $ep, reconstruction FID $fid"
if [ $mode = train ] && ! python -c "import sys; sys.exit(0 if float('$fid') < 0.2 else 1)"; then echo "gate failed (FID >= 0.2)"; exit 1; fi
tmp=$(mktemp --suffix=.yaml); trap 'rm -f "$tmp"' EXIT
python - "$tmp" "$out" "$mode" <<'PY'
import os, sys
from omegaconf import OmegaConf
dst, out, mode = sys.argv[1:4]
c = OmegaConf.load('configs/sl05.yaml'); c.NAME = f'{os.path.basename(out)}_latent_flow'   # output dir: ../experiments/mld/<YYYY_MM>/<NAME>
if mode == 'debug':
    c.TRAIN.END_EPOCH = 2
OmegaConf.save(c, dst)
PY
export LEN_DROP_P=0.05 FC_HEAD_LR=1e-4 RESUME_CKPT="$resume" CSA_ADAPTER="$(realpath "$out/A/adapters/e$ep.pt")"
# resuming our own checkpoint: its optimizer already holds the frame-count head as param group 2
[ "$resume" != none ] && export FC_HEAD_IN_OPT=1
[ $mode = debug ] && export DEBUG_BATCHES=20 WANDB_MODE=offline
python train_latent_flow.py --cfg "$tmp" --batch_size 64 --nodebug
