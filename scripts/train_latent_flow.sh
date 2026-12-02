#!/bin/bash
# Frame-count-conditioned latent flow (released recipe SL05): from the frozen VAE, 800 epochs, single GPU, batch 64.
# Frame count is dropped for 5 % of the training rows (enables length CFG at inference).
# Usage: bash scripts/train_latent_flow.sh [debug]     (debug: 2 epochs x 20 batches, W&B offline)
set -euo pipefail
cd "$(dirname "$0")/../latent_flow"
export LEN_DROP_P=0.05 FC_HEAD_LR=1e-4 RESUME_CKPT=${RESUME_CKPT:-none}
cfg=configs/sl05.yaml
if [ "${1:-}" = debug ]; then
  export DEBUG_BATCHES=20 WANDB_MODE=offline
  python - <<'PY'
from omegaconf import OmegaConf
c = OmegaConf.load('configs/sl05.yaml'); c.TRAIN.END_EPOCH = 2
c.NAME = 'latent_flow_sl05_debug'; c.FOLDER_EXP = '../experiments/latent_flow_sl05_debug'; OmegaConf.save(c, '/tmp/dimot_sl05_debug.yaml')
PY
  cfg=/tmp/dimot_sl05_debug.yaml
fi
python train_latent_flow.py --cfg $cfg --batch_size 64 --nodebug
