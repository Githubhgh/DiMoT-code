"""Train the frame-count-conditioned latent flow (released recipe: SL05).

Text + frame count -> 16 x 64 latent of the frozen motion VAE (checkpoints/tokenizer_vae.ckpt). The frame-count embedding is added to
all latent tokens (zero-initialised, separate learning rate FC_HEAD_LR); LEN_DROP_P drops the frame count during training
so that length classifier-free guidance (LEN_CFG_W at inference) is available.

Usage (cwd = latent_flow/):
    LEN_DROP_P=0.05 FC_HEAD_LR=1e-4 python train_latent_flow.py --cfg configs/sl05.yaml --batch_size 64 --nodebug

Environment:
    RESUME_CKPT      unset / 'none': start from the pretrained VAE only (released recipe);
                     <path>: resume one of this run's own whole-epoch checkpoints.
    DEBUG_BATCHES    >0: limit training to this many batches per epoch and skip validation (smoke test).
    GPU_RESERVE_FREE_GB  >=0: after start-up, pre-allocate the card's spare memory in the PyTorch cache and leave this
                     many GB free (topped up at every epoch). Default -1 = off.
    CSA_ADAPTER      optional: CSA adapter (.pt from train_csa_dmhf.py, or a CSA latent-flow checkpoint). The latent flow is then
                     trained from scratch on z = A(E(x)) with A frozen; A is saved in the checkpoints as csa_adapter.*.
"""
import os

os.environ['JOINT_PERSON'] = "False"; os.environ['VAE_ALIGN'] = 'False'; os.environ['vis'] = "skele"
os.environ['VAE_FT'] = 'True'; os.environ['mld_current_epoch'] = '0'
import functools
import torch
torch.load = functools.partial(torch.load, weights_only=False)  # the checkpoints store OmegaConf objects; load trusted files only
import pytorch_lightning as pl
from omegaconf import OmegaConf
from mld.utils.logger import create_logger
from mld.utils.config import parse_args
from mld.data.base import get_datasets
from mld.models.model_utils import get_model
from mld.models.train_utils import ILDTrainingUtils


class GpuReserve(pl.Callback):
    def _hold(self, why):
        keep = float(os.environ.get('GPU_RESERVE_FREE_GB', '-1'))
        if keep < 0 or not torch.cuda.is_available():
            return
        free, total = torch.cuda.mem_get_info(); n = int(free - keep * 2 ** 30)
        if n > 2 * 2 ** 30:
            x = torch.empty(n, dtype=torch.uint8, device='cuda'); del x  # no empty_cache(): the caching allocator keeps the block for training
            print(f'GPU reserve ({why}): +{n / 2 ** 30:.1f} GB, {keep:.0f} GB left free of {total / 2 ** 30:.0f} GB', flush=True)

    def on_train_start(self, trainer, pl_module): self._hold('train_start')

    def on_train_epoch_start(self, trainer, pl_module): self._hold(f'epoch {trainer.current_epoch}')


def main():
    cfg = parse_args(); os.environ['MLD'] = cfg.debug_ILD; utils = ILDTrainingUtils(cfg)
    os.environ['stage'] = cfg.TRAIN.STAGE; logger = create_logger(cfg, phase="train")
    datasets = get_datasets(cfg, logger=logger); model = get_model(cfg, datasets[0])
    if os.environ.get('CSA_ADAPTER'):
        from mld.models.csa_adapter import attach_frozen_adapter
        attach_frozen_adapter(model, os.environ['CSA_ADAPTER'], logger)
    metric_monitor = utils.build_metric_monitor(active_metrics=cfg.METRIC.TYPE)
    callbacks = utils.build_callbacks(metric_monitor, [
        {'filename': '{epoch}', 'monitor': 'step', 'mode': 'max', 'save_last': True, 'save_on_train_epoch_end': True,
         'every_n_epochs': 25, 'save_top_k': -1}])  # every 25 epochs; in-training validation runs every LOGGER.VAL_EVERY_STEPS epochs
    callbacks.append(GpuReserve())
    os.environ['mld_plot_dir'] = cfg.FOLDER_EXP
    dbg = int(os.environ.get('DEBUG_BATCHES', '0'))
    trainer = pl.Trainer(benchmark=False, max_epochs=cfg.TRAIN.END_EPOCH, accelerator=cfg.ACCELERATOR, devices=cfg.DEVICE, strategy='auto',
                         default_root_dir=cfg.FOLDER_EXP, log_every_n_steps=cfg.LOGGER.VAL_EVERY_STEPS, deterministic=False,
                         enable_progress_bar=True, logger=utils.get_loggers(), callbacks=callbacks,
                         check_val_every_n_epoch=cfg.LOGGER.VAL_EVERY_STEPS, num_sanity_val_steps=0, gradient_clip_val=None,
                         **({'limit_train_batches': dbg, 'limit_val_batches': 0} if dbg else {}))
    logger.info(OmegaConf.to_yaml(cfg))
    resume = os.environ.get('RESUME_CKPT', 'none')
    if resume in ('', 'none'):  # from scratch: pretrained VAE only
        utils.load_pretrained(model, logger); trainer.fit(model, datamodule=datasets[0])
    else:
        trainer.fit(model, datamodule=datasets[0], ckpt_path=resume)
    logger.info("Training ends!")


if __name__ == "__main__":
    main()
