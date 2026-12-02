"""AlphaFlow v2 run control: explicit post-restore LR override and scratch-run deadline monitor."""
import json
import os
import time
from pathlib import Path

import torch
from pytorch_lightning.callbacks import Callback

from mld.utils.resume_monitor import ResumeMonitor


def _write(model, name, value):
    path = Path(model.cfg.FOLDER_EXP) / name
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


class LROverrideAfterRestore(Callback):
    """Set every param-group LR once, after Lightning restored optimizer state.

    Adam moments/step counters are left untouched; this is verified and recorded.
    Must be registered BEFORE ResumeMonitor so its receipt shows the new LR.
    """

    def __init__(self, lr):
        self.lr = float(lr)

    def on_train_start(self, trainer, pl_module):
        optimizer = trainer.optimizers[0]
        if trainer.lr_scheduler_configs:
            raise RuntimeError("LR override assumes no LR scheduler")

        def moments():
            return {id(p): (float(s["step"]) if torch.is_tensor(s.get("step")) else s.get("step"),
                            float(s["exp_avg"].double().sum()), float(s["exp_avg_sq"].double().sum()))
                    for p, s in optimizer.state.items()}

        before_state = moments()
        if not before_state:
            raise RuntimeError("LR override expects restored optimizer state")
        before = [g["lr"] for g in optimizer.param_groups]
        for group in optimizer.param_groups:
            group["lr"] = self.lr
        if moments() != before_state:
            raise RuntimeError("LR override changed optimizer moments")
        receipt = dict(lr_before=before, lr_after=[g["lr"] for g in optimizer.param_groups],
                       optimizer_state_entries=len(before_state), global_step=trainer.global_step,
                       epoch=trainer.current_epoch)
        _write(pl_module, "lr_override_receipt.json", receipt)
        print("LR_OVERRIDE", json.dumps(receipt), flush=True)


class ScratchMonitor(ResumeMonitor):
    """ResumeMonitor's progress/finite-gradient/deadline/last.ckpt logic for fresh runs."""

    def __init__(self):
        super().__init__(expected_epoch=-1, expected_step=0)

    def on_train_start(self, trainer, pl_module):
        pl_module.on_train_start()
        if trainer.global_step != 0 or trainer.current_epoch != 0:
            raise RuntimeError("Scratch run must start at step 0 / epoch 0")
        sampler = pl_module.sampler
        self.started = time.time()
        receipt = dict(epoch=0, global_step=0, alpha=sampler.get_alpha(0),
                       curriculum=getattr(sampler, "curriculum", None),
                       k_s=getattr(sampler, "k_s", None), k_e=getattr(sampler, "k_e", None),
                       learning_rates=[g["lr"] for g in trainer.optimizers[0].param_groups],
                       trainable_params=sum(p.numel() for p in pl_module.parameters() if p.requires_grad),
                       cuda_name=torch.cuda.get_device_name(), pid=os.getpid(), started_at=self.started)
        _write(pl_module, "start_receipt.json", receipt)
        print("START_RECEIPT", json.dumps(receipt), flush=True)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        self.batch_start = time.monotonic()
