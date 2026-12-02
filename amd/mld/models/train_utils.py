import os
import torch
import pytorch_lightning as pl
from pytorch_lightning import loggers as pl_loggers
from pytorch_lightning.callbacks import ModelCheckpoint
from omegaconf import OmegaConf


import subprocess

def get_latest_commit_from_origin_main():
    """获取 origin/main 的最新提交 commit"""
    try:
        # 获取完整的 commit hash
        full_sha = subprocess.check_output(
            'git rev-parse origin/main',
            shell=True,
            stderr=subprocess.STDOUT
        ).decode('utf-8').strip()
        
        # 获取简短的 commit hash（前12位）
        short_sha = full_sha[:12]
        
        # 获取 commit 信息（作者、时间、消息等）
        commit_info = subprocess.check_output(
            'git log -1 --format="%H %h %an %ai %s" origin/main',
            shell=True,
            stderr=subprocess.STDOUT
        ).decode('utf-8').strip()
        
        print(f"Full SHA: {full_sha}")
        print(f"Short SHA: {short_sha}")
        print(f"Commit info: {commit_info}")
        
        return full_sha
    except subprocess.CalledProcessError as e:
        print(f"Error: {e.output.decode('utf-8')}")
        return None

def split_motion_components(motion):
    assert motion.shape[-1] == 262 or motion.shape[-1] == 524, "The input motion should have 262 or 524 feature dimensions."
    
    if motion.shape[-1] == 524:
        # 双人动作拆分
        motion_a = motion[..., :262]
        motion_b = motion[..., 262:]
        joints_a, joints_vel_a, joints_rot_a, joints_fc_a = split_motion_components(motion_a)
        joints_b, joints_vel_b, joints_rot_b, joints_fc_b = split_motion_components(motion_b)
        joints = torch.cat((joints_a, joints_b), dim=-2)
        joints_vel = torch.cat((joints_vel_a, joints_vel_b), dim=-2)
        joints_rot = torch.cat((joints_rot_a, joints_rot_b), dim=-2)
        joints_fc = torch.cat((joints_fc_a, joints_fc_b), dim=-1)
        return joints, joints_vel, joints_rot, joints_fc
    
    joints = motion[..., :22*3]
    joints_vel = motion[..., 22*3: 22*3+22*3]
    joints_rot = motion[..., 44*3:44*3+21*6]
    joints_fc = motion[..., -4:]
    
    return joints, joints_vel, joints_rot, joints_fc

class ILDTrainingUtils:
    def __init__(self, cfg):
        self.cfg = cfg
        self._init_env()
        self._set_seed()
        self._set_gpu()

    def _init_env(self):
        if 'debug' in os.environ.get('MLD', ''):
            print('Now In Debug Mode###############################################')
            print('Now In Debug Mode###############################################')
            print('Now In Debug Mode###############################################')
            self.cfg.NAME = self.cfg.get('DEBUG_NAME', 'Debug3')
            self.cfg.LOGGER.WANDB.RESUME_ID = 'Debug3'
            self.cfg.DEVICE = [0]
            self.cfg.LOGGER.VAL_EVERY_STEPS = 1

    def _set_seed(self):
        pl.seed_everything(self.cfg.SEED_VALUE)

    def _set_gpu(self):
        if self.cfg.ACCELERATOR == "gpu":
            os.environ["PYTHONWARNINGS"] = "ignore"
            os.environ["TOKENIZERS_PARALLELISM"] = "false"

    def handle_resume(self):
        """处理断点恢复逻辑，返回更新后的 cfg"""
        if self.cfg.TRAIN.RESUME:
            resume = self.cfg.TRAIN.RESUME
            backcfg = self.cfg.TRAIN.copy()
            if os.path.exists(resume):
                file_list = sorted(os.listdir(resume), reverse=True)
                for item in file_list:
                    if item.endswith(".yaml"):
                        self.cfg = OmegaConf.load(os.path.join(resume, item))
                        self.cfg.TRAIN = backcfg
                        break
                checkpoint_dir = os.path.join(resume, "checkpoints")
                if os.path.exists(checkpoint_dir):
                    checkpoints = sorted(os.listdir(checkpoint_dir), reverse=True)
                    valid_checkpoints = [
                        f for f in checkpoints 
                        if f.endswith('.ckpt') and 'epoch=' in f
                    ]
                    checkpoints = valid_checkpoints if valid_checkpoints else checkpoints
                else:
                    checkpoints = []
                for checkpoint in checkpoints:
                    if "epoch=" in checkpoint:
                        self.cfg.TRAIN.PRETRAINED = os.path.join(resume, "checkpoints", checkpoint)
                        break
                if os.path.exists(os.path.join(resume, "wandb")):
                    wandb_list = sorted(os.listdir(os.path.join(resume, "wandb")), reverse=True)
                    for item in wandb_list:
                        if "run-" in item:
                            self.cfg.LOGGER.WANDB.RESUME_ID = item.split("-")[-1]
            else:
                raise ValueError("Resume path is not right.")
        return self.cfg

    def get_loggers(self):
        """构造并返回 Loggers 列表"""
        loggers = []
        if self.cfg.LOGGER.WANDB.PROJECT:
            wandb_logger = pl_loggers.WandbLogger(
                project=self.cfg.LOGGER.WANDB.PROJECT,
                offline=self.cfg.LOGGER.WANDB.OFFLINE,
                id=self.cfg.FOLDER_EXP.split("/")[-1],#self.cfg.NAME,
                save_dir=self.cfg.FOLDER_EXP,
                version="",
                name=self.cfg.FOLDER_EXP.split("/")[-1],
                anonymous=False,
                log_model=False,
            )
            loggers.append(wandb_logger)
            wandb_logger.log_hyperparams(OmegaConf.to_container(self.cfg, resolve=True))

        if self.cfg.LOGGER.TENSORBOARD:
            tb_logger = pl_loggers.TensorBoardLogger(save_dir=self.cfg.FOLDER_EXP,
                                                     sub_dir="tensorboard",
                                                     version="",
                                                     name="")
            loggers.append(tb_logger)
        return loggers

    def build_metric_monitor(self, active_metrics=None):
        """自动构建 metric monitor 字典
        
        Args:
            active_metrics: 激活的 metrics 类型列表，例如 ['TemosMetric', 'TM2TMetrics']
                           如果为 None，则从 cfg 读取
        
        Returns:
            metric_monitor: 用于 ProgressLogger 的字典
        """
        if active_metrics is None:
            # 从配置文件读取激活的 metrics
            active_metrics = getattr(self.cfg.METRIC, 'TYPES', ['TemosMetric', 'TM2TMetrics'])
        
        metric_monitor = {}
        
        # Reconstruction metrics (common to all)
        metric_monitor.update({
            "Train_jf": "recons/text2jfeats/train",
            "Val_jf": "recons/text2jfeats/val",
            "Train_rf": "recons/text2rfeats/train",
            "Val_rf": "recons/text2rfeats/val",
        })
        
        # TemosMetric: APE & AVE
        if 'TemosMetric' in active_metrics:
            metric_monitor.update({
                "APE root": "Metrics/APE_root",
                "APE mean pose": "Metrics/APE_mean_pose",
                "AVE root": "Metrics/AVE_root",
                "AVE mean pose": "Metrics/AVE_mean_pose",
            })
        
        # TM2TMetrics: R-precision, FID, Diversity, Matching Score
        if 'TM2TMetrics' in active_metrics:
            metric_monitor.update({
                "R_TOP_1": "Metrics/R_precision_top_1",
                "R_TOP_2": "Metrics/R_precision_top_2",
                "R_TOP_3": "Metrics/R_precision_top_3",
                "gt_R_TOP_1": "Metrics/gt_R_precision_top_1",
                "gt_R_TOP_2": "Metrics/gt_R_precision_top_2",
                "gt_R_TOP_3": "Metrics/gt_R_precision_top_3",
                "FID": "Metrics/FID",
                "gt_FID": "Metrics/gt_FID",
                "Diversity": "Metrics/Diversity",
                "gt_Diversity": "Metrics/gt_Diversity",
                "MM dist": "Metrics/Matching_score",
                "Accuracy": "Metrics/accuracy",
                "gt_Accuracy": "Metrics/gt_accuracy",
            })
        
        # MRMetrics: MPJPE, PAMPJPE, ACCEL
        if 'MRMetrics' in active_metrics:
            metric_monitor.update({
                "MPJPE": "Metrics/MPJPE",
                "PAMPJPE": "Metrics/PAMPJPE",
                "ACCEL": "Metrics/ACCEL",
            })
        
        # InterHuman-specific geometric metrics
        if 'TemosMetric' in active_metrics:
            metric_monitor.update({
                "GA_VEL": "Metrics/GA_VEL",
                "GA_BL": "Metrics/GA_BL",
                "GA_FC": "Metrics/GA_FC",
                "GA_POSE": "Metrics/GA_POSE",
                "GA_TR": "Metrics/GA_TR",
                "GB_VEL": "Metrics/GB_VEL",
                "GB_BL": "Metrics/GB_BL",
                "GB_FC": "Metrics/GB_FC",
                "GB_POSE": "Metrics/GB_POSE",
                "GB_TR": "Metrics/GB_TR",
                "Inter_DM": "Metrics/Inter_DM",
                "Inter_JA": "Metrics/Inter_JA",
                "Inter_RO": "Metrics/Inter_RO",
            })
        
        return metric_monitor

    def build_callbacks(self, metric_monitor, checkpoint_configs):
        """构建 callbacks 列表
        
        Args:
            metric_monitor: metric monitor 字典
            checkpoint_configs: checkpoint 配置列表，每个元素是字典，包含：
                - monitor: 监控的指标名
                - mode: 'min' 或 'max'
                - filename: 文件名模板
                - every_n_epochs: 每 N 个 epoch 保存一次（可选）
                - save_top_k: 保存最好的 K 个（可选）
                - save_last: 是否保存最后一个（可选）
        
        Returns:
            callbacks: PyTorch Lightning callbacks 列表
        """
        from mld.utils.logger import ProgressLogger
        
        callbacks = [
            pl.callbacks.RichProgressBar(),
            ProgressLogger(metric_monitor=metric_monitor),
        ]
        
        # 根据配置动态创建 ModelCheckpoint
        for ckpt_cfg in checkpoint_configs:
            checkpoint_kwargs = {
                'dirpath': os.path.join(self.cfg.FOLDER_EXP, "checkpoints"),
                'filename': ckpt_cfg['filename'],
                'monitor': ckpt_cfg.get('monitor', 'step'),
                'mode': ckpt_cfg.get('mode', 'max'),
                'verbose': ckpt_cfg.get('verbose', True),
                'auto_insert_metric_name': ckpt_cfg.get('auto_insert_metric_name', False),
            }
            
            # 添加可选参数
            if 'every_n_epochs' in ckpt_cfg:
                checkpoint_kwargs['every_n_epochs'] = ckpt_cfg['every_n_epochs']
            if 'save_top_k' in ckpt_cfg:
                checkpoint_kwargs['save_top_k'] = ckpt_cfg['save_top_k']
            if 'save_last' in ckpt_cfg:
                checkpoint_kwargs['save_last'] = ckpt_cfg['save_last']
            if 'save_on_train_epoch_end' in ckpt_cfg:
                checkpoint_kwargs['save_on_train_epoch_end'] = ckpt_cfg['save_on_train_epoch_end']
            
            callbacks.append(ModelCheckpoint(**checkpoint_kwargs))
        
        return callbacks

    def load_pretrained(self, model, logger):
        """加载 VAE 和 Diffusion 的预训练权重"""
        # VAE Loading
        if self.cfg.TRAIN.PRETRAINED_VAE:
            logger.info("Loading pretrain vae from {}".format(self.cfg.TRAIN.PRETRAINED_VAE))
            logger.info("(Note: Path may be overridden by PRETRAINED_VAE_PATH in train_ILD.py)")
            state_dict = torch.load(self.cfg.TRAIN.PRETRAINED_VAE, map_location="cpu", weights_only=False)["state_dict"]
            from collections import OrderedDict
            vae_dict = OrderedDict()
            for k, v in state_dict.items():
                if k.split(".")[0] == "vae":
                    name = k.replace("vae.", "")
                    vae_dict[name] = v
            try:
                model.vae.load_state_dict(vae_dict, strict=True)
                logger.info("VAE loaded from: {}".format(self.cfg.TRAIN.PRETRAINED_VAE))
            except RuntimeError as e:
                error_str = str(e)
                # 检测特定的维度不匹配 (262 vs 524)
                if "size mismatch" in error_str and "262" in error_str and "524" in error_str:
                    logger.error("\n" + "="*20)
                    logger.error("请检查VAE是单人版(262)还是双人版(524)，并确保与当前模型配置一致。")
                    logger.error("="*20 + "\n")
                    # 打印完针对性提示后，依然抛出异常终止程序，因为维度不匹配无法继续训练
                    raise e
                else:
                    # 如果是其他 RuntimeError，直接抛出
                    raise e

        # Model Loading
        if self.cfg.TRAIN.PRETRAINED:
            logger.info("Loading pretrain mode from {}".format(self.cfg.TRAIN.PRETRAINED))
            logger.info("Attention! VAE will be recovered")
            state_dict = torch.load(self.cfg.TRAIN.PRETRAINED, map_location="cpu")["state_dict"]
            from collections import OrderedDict
            new_state_dict = OrderedDict()
            for k, v in state_dict.items():
                if k not in ["denoiser.sequence_pos_encoding.pe"]:
                    new_state_dict[k] = v
            a, b = model.load_state_dict(new_state_dict, strict=False)
            logger.info("Model loaded from: {}".format(self.cfg.TRAIN.PRETRAINED))
            if len(a) > 0 or len(b) > 0:
                logger.warning("Some weights are not loaded:")
                if len(a) > 0:
                    logger.warning("Missing keys: {}".format(a))
                if len(b) > 0:
                    logger.warning("Unexpected keys: {}".format(b))
