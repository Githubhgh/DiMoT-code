"""Auditable restoration and resumable stopping for this experiment family."""
import json
import os
import time
from pathlib import Path
import torch
from pytorch_lightning.callbacks import Callback
from pytorch_lightning.plugins.io import TorchCheckpointIO


class TrustedResumeCheckpointIO(TorchCheckpointIO):
    """Read full training state only from the explicitly selected, owned checkpoint."""
    def __init__(self, resume_path):
        super().__init__()
        self.resume_path = Path(resume_path).resolve()

    def load_checkpoint(self, path, map_location=None):
        if Path(path).resolve() != self.resume_path:
            return super().load_checkpoint(path, map_location=map_location)
        checkpoint = torch.load(path, map_location=map_location or 'cpu', weights_only=False)
        fit = checkpoint['loops']['fit_loop']
        progress = fit['epoch_progress']['current']
        batches = fit['epoch_loop.batch_progress']
        validation = fit['epoch_loop.val_loop.batch_progress']
        # This Lightning version saves best checkpoints inside validation, before
        # increment_processed(). Both training and validation have already finished.
        # Match the bookkeeping of an epoch-end checkpoint without replaying batches.
        if progress['processed'] < progress['started']:
            complete = lambda p: p['is_last_batch'] and p['current']['ready'] > 0 and all(
                p['current'][key] == p['current']['ready']
                for key in ['completed', 'started', 'processed'])
            if not (complete(batches) and complete(validation)
                    and progress['started'] == checkpoint['epoch'] + 1
                    and progress['processed'] == checkpoint['epoch']):
                raise RuntimeError('Checkpoint is not at a fully completed epoch boundary')
            if checkpoint.get('lr_schedulers'):
                raise RuntimeError('Epoch-boundary normalization requires no pending LR scheduler')
            for scope in ['current', 'total']:
                fit['epoch_progress'][scope]['processed'] = fit['epoch_progress'][scope]['started']
            print('NORMALIZED_COMPLETED_EPOCH', checkpoint['epoch'], checkpoint['global_step'], flush=True)
        return checkpoint


class ResumeMonitor(Callback):
    def __init__(self, expected_epoch, expected_step):
        self.expected_epoch = int(expected_epoch)
        self.expected_step = int(expected_step)
        self.started = None
        self.first_step = None

    def _write(self, model, name, value):
        path = Path(model.cfg.FOLDER_EXP) / name
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(value, indent=2))
        temporary.replace(path)

    def on_train_start(self, trainer, pl_module):
        pl_module.on_train_start()
        alpha = pl_module.sampler.get_alpha(trainer.global_step)
        if trainer.global_step != self.expected_step:
            raise RuntimeError(f"Restored step {trainer.global_step} != {self.expected_step}")
        loop_epoch = int(pl_module.cfg.TRAIN.get('RESUME_LOOP_EPOCH', self.expected_epoch + 1))
        # Forks taken inside the curriculum (2026-11-13, FG) declare the alpha they expect via TRAIN.RESUME_EXPECT_ALPHA.
        want_alpha = float(pl_module.cfg.TRAIN.get('RESUME_EXPECT_ALPHA', 0.0))
        if trainer.current_epoch != loop_epoch or (want_alpha >= 0 and abs(alpha - want_alpha) > 1e-4):  # < 0: no alpha check (debug chains)
            raise RuntimeError(f"Unexpected resumed epoch/alpha: {trainer.current_epoch}, {alpha}")
        self.started = time.time()
        receipt = dict(epoch=trainer.current_epoch, global_step=trainer.global_step,
                       alpha=alpha,
                       k_s=getattr(pl_module.sampler, 'k_s', getattr(pl_module.sampler, 'change_init_steps', None)),
                       k_e=getattr(pl_module.sampler, 'k_e', getattr(pl_module.sampler, 'change_end_steps', None)),
                       learning_rates=[g['lr'] for g in trainer.optimizers[0].param_groups],
                       optimizer_state_entries=len(trainer.optimizers[0].state),
                       mix_probability=pl_module.cfg.DISCORD.get('GENERATED_LATENT_PROB', 0),
                       cuda_name=torch.cuda.get_device_name(), pid=os.getpid(), started_at=self.started)
        self._write(pl_module, "resume_receipt.json", receipt)
        print("RESUME_RECEIPT", json.dumps(receipt), flush=True)

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if trainer.global_step == self.expected_step and trainer.current_epoch != self.expected_epoch + 1:
            raise RuntimeError('Resume would repeat a completed training epoch')
        self.batch_start = time.monotonic()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        loss = outputs['loss'] if isinstance(outputs, dict) else outputs
        if not torch.isfinite(loss).all():
            raise RuntimeError("Non-finite training loss")
        if batch_idx == 0 or trainer.global_step % 50 == 0:
            gradients = [p.grad for p in pl_module.parameters() if p.requires_grad and p.grad is not None]
            if not gradients or any(not torch.isfinite(g).all() for g in gradients):
                raise RuntimeError("Missing or non-finite training gradients")
            receipt = dict(epoch=trainer.current_epoch, global_step=trainer.global_step,
                           loss=float(loss.detach()), batch_seconds=time.monotonic()-self.batch_start,
                           mix_count=getattr(pl_module, '_last_mix_count', 0), batch_size=len(batch['text']),
                           alpha=pl_module.sampler.get_alpha(trainer.global_step),
                           gpu_memory_peak_bytes=torch.cuda.max_memory_allocated(), timestamp=time.time())
            self._write(pl_module, "training_progress.json", receipt)
            print("TRAIN_PROGRESS", json.dumps(receipt), flush=True)
        # A scheduler deadline is supplied by the launcher, leaving time to save.
        stop_at = os.environ.get('ALPHA_STOP_AT')
        if stop_at and time.time() >= float(stop_at):
            trainer.should_stop = True

    def on_train_end(self, trainer, pl_module):
        trainer.save_checkpoint(str(Path(pl_module.cfg.FOLDER_EXP)/'checkpoints'/'last.ckpt'))
        self._write(pl_module, "training_end.json", dict(epoch=trainer.current_epoch,
                    global_step=trainer.global_step, target_epochs=trainer.max_epochs,
                    timestamp=time.time()))
