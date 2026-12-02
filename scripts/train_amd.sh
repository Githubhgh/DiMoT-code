#!/bin/bash
# AMD training, 1400 epochs; components are added at epochs 925 and 1150, each phase resuming the previous one.
# Usage: bash scripts/train_amd.sh [debug]   or   bash scripts/train_amd.sh <stage1|stage2|stage3> [ckpt]
set -euo pipefail
cd "$(dirname "$0")/../amd"

phase() {  # phase <stage> <resume ckpt or ""> <train|debug>
  local stage=$1 resume=$2 mode=$3 cfg extra=""
  case $stage in
    stage1) cfg=configs/stage1_fgs.yaml ;;
    stage2) cfg=configs/stage2_godp.yaml ;;
    stage3) cfg=configs/stage3_sdl25.yaml ;;
    *) echo "unknown stage $stage" >&2; exit 2 ;;
  esac
  if [ $stage = stage3 ]; then export LATENT_KEEP=1 LATENT_OWN_TEXT=1 LEN_CFG_W=1.25; else unset LATENT_KEEP LATENT_OWN_TEXT LEN_CFG_W; fi
  [ $mode = debug ] && { export WANDB_MODE=offline; extra="--debug_ILD debug"; }
  local tmp; tmp=$(mktemp --suffix=.yaml)
  python - "$cfg" "$tmp" "$resume" "$mode" <<'PY'
import re, sys
from omegaconf import OmegaConf
src, dst, resume, mode = sys.argv[1:5]
c = OmegaConf.load(src)
c.TRAIN.RESUME_CHECKPOINT = resume  # '' for the first phase
if mode == 'debug':
    start = int(re.search(r'(\d+)\.ckpt$', resume).group(1)) + 1 if resume else 0
    c.TRAIN.END_EPOCH = start + 2; c.TRAIN.CHECKPOINT_EVERY_N_EPOCHS = 1
    if resume:  # the resume guard expects the released step counts; take them from the debug checkpoint instead
        import torch
        ck = torch.load(resume, map_location='cpu', weights_only=False)
        c.TRAIN.RESUME_EPOCH, c.TRAIN.RESUME_STEP, c.TRAIN.RESUME_LOOP_EPOCH = ck['epoch'], ck['global_step'], start
        c.TRAIN.RESUME_EXPECT_ALPHA = -1  # 2 debug epochs end inside the alpha-flow curriculum
    c.NAME = c.DEBUG_NAME = c.NAME + '_debug'; c.FOLDER_EXP = c.FOLDER_EXP + '_debug'
OmegaConf.save(c, dst)
PY
  python train_ILD.py --cfg "$tmp" --batch_size 64 --nodebug $extra
  rm -f "$tmp"
}

last_ckpt() {  # newest <N>.ckpt of a phase run (output dir: ../experiments/mld/<YYYY_MM>/DIFF_<NAME>/checkpoints)
  ls -t ../experiments/mld/*/*"$1"/checkpoints/"$2".ckpt 2>/dev/null | head -1 || true
}

case "${1:-all}" in
  stage1|stage2|stage3)
    resume=${2:-}; [ -n "$resume" ] && resume=$(realpath "$resume")
    if [ "$1" != stage1 ] && [ -z "$resume" ]; then echo "$1 needs the last checkpoint of the previous phase" >&2; exit 2; fi
    phase "$1" "$resume" train ;;
  all|debug)
    mode=train; sfx=""; e1=924; e2=1149
    if [ "${1:-all}" = debug ]; then mode=debug; sfx=_debug; e1=1; e2=3; fi
    phase stage1 "" $mode
    c1=$(last_ckpt amd_stage1_fgs$sfx $e1); [ -n "$c1" ] || { echo "missing phase-1 checkpoint $e1.ckpt" >&2; exit 1; }
    phase stage2 "$(realpath "$c1")" $mode
    c2=$(last_ckpt amd_stage2_godp$sfx $e2); [ -n "$c2" ] || { echo "missing phase-2 checkpoint $e2.ckpt" >&2; exit 1; }
    phase stage3 "$(realpath "$c2")" $mode ;;
  *) echo "usage: train_amd.sh [debug] | <stage1|stage2|stage3> [ckpt]" >&2; exit 2 ;;
esac
