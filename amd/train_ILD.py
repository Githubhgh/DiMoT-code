import os
import pytorch_lightning as pl
from omegaconf import OmegaConf
from mld.utils.logger import create_logger
from mld.utils.config import parse_args
from mld.data.base import get_datasets
from mld.models.model_utils import get_model
from mld.models.train_utils import ILDTrainingUtils, get_latest_commit_from_origin_main
from mld.utils.resume_monitor import ResumeMonitor, TrustedResumeCheckpointIO

# 0. Global Setup
os.environ['JOINT_PERSON'] = "False"

PRETRAINED_VAE_PATH = None #'exp_251208/mld/2025_12/251213_vae_L9_D1632_noloss1e-3_512ada/backup/epoch=1224-fid=0.07.ckpt' #None 

GRADIENT_CLIP_VAL = None


### Checkpointing Settings
CHECKPOINT_EVERY_N_EPOCHS = 200
CHECKPOINT_SAVE_TOP_K = 2
FID_CHECKPOINT_SAVE_TOP_K = 1

os.environ['vis'] = "skele"
os.environ['VAE_FT'] = 'False'
os.environ['mld_current_epoch'] = str(0)





def main():
    assert os.environ.get('JOINT_PERSON') == 'True' or os.environ.get('JOINT_PERSON') == 'False', "JOINT_PERSON must be 'True' or 'False'"
    assert PRETRAINED_VAE_PATH is None or os.path.exists(PRETRAINED_VAE_PATH), "PRETRAINED_VAE_PATH must be a valid path or None"
    assert os.environ.get('vis') in ['skele', 'smpl'], "vis must be 'skele' or 'smpl'"
    assert os.environ.get('VAE_FT') in ['True', 'False'], "VAE_FT must be 'True' or 'False'"
    assert GRADIENT_CLIP_VAL is None or GRADIENT_CLIP_VAL > 0, "GRADIENT_CLIP_VAL must be None or a positive number"


    # 1. Configuration (The Rules / 规则层)
    cfg = parse_args()
    assert cfg.debug_ILD in ['debug', ''], "debug_ILD must be 'debug' or ''"
    os.environ['MLD'] = cfg.debug_ILD
    utils = ILDTrainingUtils(cfg)
    # Handle resume (updates cfg)
    explicit_resume = cfg.TRAIN.get("RESUME_CHECKPOINT", "")
    if explicit_resume:
        if cfg.TRAIN.RESUME or cfg.TRAIN.PRETRAINED:
            raise ValueError("RESUME_CHECKPOINT cannot be combined with legacy RESUME/PRETRAINED")
        if not os.path.isfile(explicit_resume):
            raise FileNotFoundError(explicit_resume)
    else:
        cfg = utils.handle_resume()
    
    # 强制设置 VAE 路径，只在非 VAE 训练阶段生效
    if PRETRAINED_VAE_PATH is not None and '.ckpt' in PRETRAINED_VAE_PATH:
        if cfg.TRAIN.STAGE != 'vae':
            cfg.TRAIN.PRETRAINED = PRETRAINED_VAE_PATH
        elif cfg.TRAIN.STAGE == 'vae' and os.environ.get('VAE_FT') == 'True':
            cfg.TRAIN.PRETRAINED_VAE = PRETRAINED_VAE_PATH
    
    os.environ['stage'] = cfg.TRAIN.STAGE
    logger = create_logger(cfg, phase="train")
    # 2. Definitions (The Soul / 灵魂层)
    datasets = get_datasets(cfg, logger=logger)
    logger.info("datasets module {} initialized".format("".join(cfg.TRAIN.DATASETS)))
    model = get_model(cfg, datasets[0])
    logger.info("model {} loaded".format(cfg.model.model_type))


    # 3. Metrics & Callbacks (The Goals / 目标层)
    # 自动从配置或默认值构建 metric monitor
    #active_metric_types = ['TemosMetric', 'TM2TMetrics']  # 可以从 cfg 读取
    active_metric_types = cfg.METRIC.TYPE
    metric_monitor = utils.build_metric_monitor(active_metrics=active_metric_types)
    # Checkpoint 配置 (声明式 - 只保留关键参数)
    checkpoint_configs = [
        {'filename': '{epoch}', 'monitor': 'step', 'mode': 'max', 'save_last': False, 'save_on_train_epoch_end': True, 'every_n_epochs': CHECKPOINT_EVERY_N_EPOCHS, 'save_top_k': CHECKPOINT_SAVE_TOP_K,     },{'filename': 'epoch={epoch}-fid={Metrics/FID:.2f}', 'monitor': 'Metrics/FID', 'mode': 'min','save_top_k': FID_CHECKPOINT_SAVE_TOP_K,
        },]   
    checkpoint_configs[0]['every_n_epochs'] = cfg.TRAIN.get('CHECKPOINT_EVERY_N_EPOCHS', CHECKPOINT_EVERY_N_EPOCHS)
    checkpoint_configs[0]['save_last'] = cfg.TRAIN.get('SAVE_LAST', False)
    callbacks = utils.build_callbacks(metric_monitor, checkpoint_configs)
    if explicit_resume and cfg.TRAIN.get("LR_OVERRIDE_AFTER_RESTORE", None) is not None:
        from mld.utils.v2_run_control import LROverrideAfterRestore
        callbacks.append(LROverrideAfterRestore(cfg.TRAIN.LR_OVERRIDE_AFTER_RESTORE))
    # GPU reserve, re-applied: Lightning calls torch.cuda.empty_cache() after restoring a checkpoint (and other
    # code may too), which drops the block reserved before trainer.fit. Top it up at train start / every epoch.
    from pytorch_lightning.callbacks import Callback as _Callback

    class _GPUReserve(_Callback):
        @staticmethod
        def _hold(tag):
            try:
                import torch
                keep = float(os.environ.get("GPU_RESERVE_FREE_GB", "-1"))
                ndev = len(cfg.DEVICE) if hasattr(cfg.DEVICE, "__len__") else 1
                if keep < 0 or ndev != 1 or not torch.cuda.is_available():
                    return
                free, total = torch.cuda.mem_get_info()
                n = int(free - keep * 2 ** 30)
                hold = os.environ.get("GPU_RESERVE_HOLD_GB")  # shared card: hold this many GB in THIS process
                if hold:
                    n = min(int(float(hold) * 2 ** 30 - torch.cuda.memory_reserved()), int(free - 2 * 2 ** 30))
                if n > 2 * 2 ** 30:
                    x = torch.empty(n, dtype=torch.uint8, device="cuda")
                    del x  # no empty_cache(): the caching allocator keeps the block
                    logger.info(f"GPU reserve ({tag}): held +{n / 2 ** 30:.1f} GB, left {keep:.0f} GB free of {total / 2 ** 30:.0f} GB")
            except Exception as e:  # never block training on the reserve
                logger.info(f"GPU reserve ({tag}) skipped: {e!r}")

        def on_train_start(self, trainer, pl_module):
            self._hold("train_start")

        def on_train_epoch_start(self, trainer, pl_module):
            self._hold("epoch_start")

    callbacks.append(_GPUReserve())
    if explicit_resume:
        callbacks.append(ResumeMonitor(cfg.TRAIN.RESUME_EPOCH, cfg.TRAIN.RESUME_STEP))
    elif cfg.get("DISCORD", {}).get("EXPERIMENT_V2", False):
        from mld.utils.v2_run_control import ScratchMonitor
        callbacks.append(ScratchMonitor())

    # Gradient monitoring callback
    grad_config = cfg.get('gradient_management', None)
    if grad_config is not None:
        from mld.utils.gradient_monitor import GradientMonitor
        gradient_monitor = GradientMonitor(
            monitor_frequency=grad_config.get('monitor_frequency', 1),
            norm_type=grad_config.get('monitor_norm_type', 2.0),
            explosion_threshold=grad_config.get('explosion_threshold', 50.0),
            log_per_layer=grad_config.get('log_per_layer', False),
            critical_layers=grad_config.get('critical_layers', []),
            log_statistics=grad_config.get('log_statistics', False),
        )
        callbacks.append(gradient_monitor)
        logger.info(f"Gradient monitoring enabled: clip_val={grad_config.get('clip_val')}, algorithm={grad_config.get('clip_algorithm', 'norm')}")
        logger.info(f"Total callbacks: {len(callbacks)}, types: {[type(cb).__name__ for cb in callbacks]}")
    os.environ['mld_plot_dir'] = os.path.join(cfg.FOLDER_EXP)
    #if 'debug' not in os.environ.get('MLD', False):
        #generate_experiment_log(output_dir=cfg.FOLDER_EXP, baseline_branch='main', include_all_levels=False, compare_commit=get_latest_commit_from_origin_main())
    logger.info("Callbacks initialized")
    
    
    # 4. Trainer (Retained in Main for Control)
    ddp_strategy = 'ddp_find_unused_parameters_true' if len(cfg.DEVICE) > 1 else 'auto'
    
    # Gradient clipping configuration from config file (or fallback to hardcoded value)
    if grad_config:
        clip_val = grad_config.get('clip_val', None)  # None means no clipping
        clip_algorithm = grad_config.get('clip_algorithm', 'norm')
    else:
        clip_val = GRADIENT_CLIP_VAL  # Fallback to hardcoded value
        clip_algorithm = 'norm'
    
    # Only apply clipping for VAE stage and if clip_val is not None
    final_clip_val = clip_val if (cfg.TRAIN.STAGE == 'vae' and clip_val is not None) else None
    clip_algorithm = None if final_clip_val is None else clip_algorithm
    trainer = pl.Trainer(benchmark=False, max_epochs=cfg.TRAIN.END_EPOCH, accelerator=cfg.ACCELERATOR, devices=cfg.DEVICE, strategy=ddp_strategy, default_root_dir=cfg.FOLDER_EXP, log_every_n_steps=cfg.LOGGER.VAL_EVERY_STEPS, 
                         deterministic=False, detect_anomaly=False, enable_progress_bar=True,  logger=utils.get_loggers(), callbacks=callbacks, check_val_every_n_epoch=cfg.LOGGER.VAL_EVERY_STEPS, num_sanity_val_steps=0,
                         gradient_clip_val=final_clip_val,
                         gradient_clip_algorithm=clip_algorithm,
                         plugins=[TrustedResumeCheckpointIO(explicit_resume)] if explicit_resume else None,
    )
    logger.info(f"Gradient clipping: {'DISABLED' if final_clip_val is None else f'ENABLED (val={final_clip_val}, algorithm={clip_algorithm})'}")
    logger.info("Trainer initialized")
    utils.load_pretrained(model, logger)
    logger.info(OmegaConf.to_yaml(cfg))
    # GPU reserve (one task per card): hold the card's spare memory inside THIS process's PyTorch cache so that
    # nobody else can load onto it; the training reuses the cached block, so this adds no OOM risk.
    # GPU_RESERVE_FREE_GB = memory left free on the card (e.g. 15); negative (default) disables.
    try:
        import torch
        _keep = float(os.environ.get("GPU_RESERVE_FREE_GB", "-1"))
        _ndev = len(cfg.DEVICE) if hasattr(cfg.DEVICE, "__len__") else 1
        if _keep >= 0 and torch.cuda.is_available() and _ndev == 1:
            _free, _total = torch.cuda.mem_get_info()
            _n = int(_free - _keep * 2 ** 30)
            if os.environ.get("GPU_RESERVE_HOLD_GB"):  # shared card: absolute per-process hold
                _n = min(int(float(os.environ["GPU_RESERVE_HOLD_GB"]) * 2 ** 30 - torch.cuda.memory_reserved()), int(_free - 2 * 2 ** 30))
            if _n > 0:
                _x = torch.empty(_n, dtype=torch.uint8, device="cuda")
                del _x  # no empty_cache(): the caching allocator keeps the block
            logger.info(f"GPU reserve: held {max(_n, 0) / 2 ** 30:.1f} GB, left {_keep:.0f} GB free of {_total / 2 ** 30:.0f} GB")
    except Exception as _e:  # never block training on the reserve
        logger.info(f"GPU reserve skipped: {_e!r}")
    if explicit_resume:
        trainer.fit(model, datamodule=datasets[0], ckpt_path=explicit_resume)
    elif cfg.TRAIN.RESUME:
        trainer.fit(model, datamodule=datasets[0], ckpt_path=cfg.TRAIN.PRETRAINED)
    else:
        trainer.fit(model, datamodule=datasets[0])
    # End
    logger.info(f"The checkpoints are stored in {trainer.checkpoint_callback.dirpath}")
    logger.info(f"The outputs of this experiment are stored in {cfg.FOLDER_EXP}")
    logger.info("Training ends!")

if __name__ == "__main__":
    main()
