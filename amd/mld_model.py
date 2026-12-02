"""
Refactored MLD Model
Motion Latent Diffusion with improved code structure and configurability
"""
import os
import numpy as np
import torch
from torch import Tensor
from torch.optim import AdamW
from torchmetrics import MetricCollection
import time
from functools import partial
from torchdiffeq import odeint

import wandb
import logging
from omegaconf import OmegaConf

from mld.utils.config import instantiate_from_config
from mld import mld_denoiser, mld_vae
from mld.mld_loss import MLDLosses
from mld.models.flow import FlowModel, FlowSampler, MeanFlowSampler
from mld.models.base import BaseModel
from mld.models.model_helpers import (
    CLIPTextEncoder, VAEHelper, MotionNormalizationHelper, InterHumanEvaluationHelper,
    apply_classifier_free_guidance, set_requires_grad, filter_timestep
)
from mld.models.discord_modules import ConditionProjectorFactory
from mld.utils.latent_mixing import mix_generated_latents, paired_latent_jitter, sdedit_paired_latents
from mld.utils.alphaflow_features import frozen_anchor, target_coordinates, motion_coordinates, motion_mask
from mld.data.utils import lengths_to_mask, MotionNormalizerTorch, MotionNormalizer
from mld.data.base import EvaluatorModelWrapper

logger = logging.getLogger(__name__)


class MLD(BaseModel):
    """
    Motion Latent Diffusion Model
    
    Stage 1: VAE training
    Stage 2: Diffusion training
    Stage 3: Joint VAE-Diffusion training
    
    Supports both single-person and dual-person motion generation
    """
    
    # ========================================
    # CONFIGURABLE PARAMETERS (High Priority)
    # ========================================

    JOINT_PERSON = os.getenv('JOINT_PERSON') == "True"   ###   <z1,z2> -> 524
    LATENT_DIM = [16, 32]  # Latent space dimensions



    APPLY_INTERLOSS = 1e-3     # 1e-3                
    APPLY_GEOLOSS = 0       # 1e-5         
    APPLY_SKELOLOSS = 0     # 0        
    

    ### Diffusion parameters
    APPLY_DIFF_IH = 'False'  # Whether to apply inter-human loss during diffusion training
    TS_THRESHOLD = 0.25       # Time step threshold for diffusion loss computation
    SCHEDULER_TYPE = "ddpm-x"  # Default fallback. Prefer configuring in yaml: model.scheduler_type
    NUM_STEPS = 10  # ODE integration steps
    GUIDANCE_SCALE = 3.0  # Classifier-free guidance scale
    OPTIM_LR = 1e-4     # Learning rate
    SINGLE_PERSON_DIM = 262
    


    # VAE parameters
    # VAE_TYPE = None  # cfg.model.vae_type or derived from motion_vae.target
    
    # Text encoder parameters
    # NUM_TRANS_LAYERS = None  # 2
    # ========================================
    
    def __init__(self, cfg, datamodule, **kwargs):
        super().__init__()   
        self.cfg = cfg
        self.datamodule = datamodule
        self.is_dual_person = self.JOINT_PERSON
        discord_cfg = cfg.get("DISCORD", {})
        self.experiment_v2 = bool(discord_cfg.get("EXPERIMENT_V2", False))
        self.residual_target = discord_cfg.get("TARGET", "full") == "residual"
        # residfix4 "refine": frozen full-target AMD (one step) + deterministic corrector regressing GT - AMD output.
        self.refine_target = discord_cfg.get("TARGET", "full") == "refine"
        if discord_cfg.get("TARGET", "full") not in {"full", "residual", "refine"}:
            raise ValueError("DISCORD.TARGET must be full, residual or refine")
        if self.refine_target and not (self.experiment_v2 and discord_cfg.get("REFINE_BASE_CKPT")):
            raise ValueError("refine target requires EXPERIMENT_V2 and DISCORD.REFINE_BASE_CKPT")
        self.jitter_probability = float(discord_cfg.get("PAIRED_JITTER_PROB", 0.0))
        self.jitter_amplitude = float(discord_cfg.get("PAIRED_JITTER_AMPLITUDE", 0.05))
        self.lowfreq_weight = float(discord_cfg.get("LOWFREQ_WEIGHT", 0.0))
        if self.residual_target or self.jitter_probability or self.lowfreq_weight:
            if not self.experiment_v2:
                raise ValueError("v2 features require DISCORD.EXPERIMENT_V2=true")
        if self.experiment_v2:
            if not discord_cfg.get("ENABLE", False) or cfg.TRAIN.STAGE != "diffusion" or cfg.model.scheduler_type != "meanflow-v":
                raise ValueError("v2 requires DisCoRD motion-space MeanFlow")
            if not discord_cfg.get("PRETRAINED_LATENT_DIFF"):
                raise ValueError("v2 inference requires frozen latent diffusion; no GT fallback")
            if self.lowfreq_weight and not self.residual_target:
                raise ValueError("Low-frequency penalty is defined only for residual targets")
            if self.jitter_probability and discord_cfg.get("GENERATED_LATENT_PROB", 0.0):
                raise ValueError("Paired jitter and unpaired generated mixing are separate controls")
            if self.jitter_probability and self.jitter_amplitude:
                sha = str(discord_cfg.get("PAIRED_JITTER_CALIBRATION_SHA256", ""))
                if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                    raise ValueError("Training calibration SHA256 required for paired jitter")
                if discord_cfg.get("PAIRED_JITTER_STD") is None:
                    raise ValueError("Training-calibrated PAIRED_JITTER_STD required")

        


        # Enforce Hardcoded Parameters
        self.latent_dim = self.LATENT_DIM


        if self.cfg.TRAIN.STAGE == "diffusion":
            ### Scheduler
            model_cfg = cfg.model
            meanflow_cfg = model_cfg.get("meanflow", None)

            self.scheduler_type = model_cfg.get("scheduler_type", self.SCHEDULER_TYPE)
            self.num_steps = model_cfg.get("num_steps", self.NUM_STEPS)
            self.guidance_scale = model_cfg.get("guidance_scale", self.GUIDANCE_SCALE)

            default_flow_method = 'rk4' if getattr(self, "FLOW_METHOD", None) is None else self.FLOW_METHOD
            self.flow_method = model_cfg.get("flow_method", default_flow_method)
            self.do_classifier_free_guidance = self.guidance_scale > 1.0
            default_uncond_prob = cfg.model.get("guidance_uncondp", 0.1)
            self.guidance_uncodp = default_uncond_prob if getattr(self, "GUIDANCE_UNCOND_PROB", None) is None else self.GUIDANCE_UNCOND_PROB

            valid_scheduler_types = ["flow-v", "meanflow-v", "ddpm-v", "ddpm-x", "ddpm-n"]
            if self.scheduler_type not in valid_scheduler_types:
                raise ValueError(
                    f"model.scheduler_type must be one of {valid_scheduler_types}, got {self.scheduler_type!r}"
                )

            if self.scheduler_type == "meanflow-v":
                if meanflow_cfg is None:
                    raise ValueError(
                        "Missing required config: model.meanflow. "
                        "This section is mandatory when model.scheduler_type == 'meanflow-v'."
                    )
                # ---- k_s / k_e: ratio-based only; resolved in on_train_start ----
                for rk in ["k_s_ratio", "k_e_ratio"]:
                    if meanflow_cfg.get(rk, None) is None:
                        raise ValueError(
                            f"model.meanflow.{rk} is required. "
                            "Use ratios; total steps are auto-computed from the trainer."
                        )
                self.meanflow_k_s_ratio = float(meanflow_cfg.get("k_s_ratio"))
                self.meanflow_k_e_ratio = float(meanflow_cfg.get("k_e_ratio"))
                # Placeholders set in on_train_start
                self.meanflow_k_s = None
                self.meanflow_k_e = None
                # -------------------------------------------------------------------
                required_meanflow_keys = ["inference_steps", "inference_method"]
                missing_meanflow_keys = [k for k in required_meanflow_keys if meanflow_cfg.get(k, None) is None]
                if missing_meanflow_keys:
                    missing_paths = ", ".join([f"model.meanflow.{k}" for k in missing_meanflow_keys])
                    raise ValueError(
                        f"Missing required MeanFlow config(s): {missing_paths}. "
                        "These fields are mandatory when model.scheduler_type == 'meanflow-v'."
                    )
                self.meanflow_gamma = float(meanflow_cfg.get("gamma", 25.0))
                self.meanflow_eta = float(meanflow_cfg.get("eta", 0.005))
                legacy_cfg_ratio = meanflow_cfg.get("cfg_ratio", None)
                if meanflow_cfg.get("cfg_dropout_prob", None) is None:
                    if legacy_cfg_ratio is not None:
                        logger.warning(
                            "model.meanflow.cfg_ratio is deprecated; mapping it to model.meanflow.cfg_dropout_prob."
                        )
                    self.meanflow_cfg_dropout_prob = float(legacy_cfg_ratio if legacy_cfg_ratio is not None else 0.1)
                else:
                    self.meanflow_cfg_dropout_prob = float(meanflow_cfg.get("cfg_dropout_prob"))

                legacy_cfg_scale = meanflow_cfg.get("cfg_scale", None)
                if meanflow_cfg.get("inference_omega", None) is None:
                    if legacy_cfg_scale is not None:
                        logger.warning(
                            "model.meanflow.cfg_scale is deprecated; mapping it to model.meanflow.inference_omega."
                        )
                    self.meanflow_inference_omega = float(legacy_cfg_scale if legacy_cfg_scale is not None else 3.0)
                else:
                    self.meanflow_inference_omega = float(meanflow_cfg.get("inference_omega"))

                self.meanflow_v_loss_weight = float(meanflow_cfg.get("v_loss_weight", 1.0))
                self.meanflow_ratio_fm = float(meanflow_cfg.get("ratio_fm", 0.5))
                self.meanflow_clamp_utgt = float(meanflow_cfg.get("clamp_utgt", 4.0))
                self.meanflow_omega_min = float(meanflow_cfg.get("omega_min", 1.0))
                self.meanflow_omega_max = float(meanflow_cfg.get("omega_max", 8.0))
                self.meanflow_inference_steps = int(meanflow_cfg.get("inference_steps"))
                self.meanflow_inference_method = str(meanflow_cfg.get("inference_method"))
            else:
                self.meanflow_k_s_ratio = None
                self.meanflow_k_e_ratio = None
                self.meanflow_k_s = None
                self.meanflow_k_e = None
                self.meanflow_gamma = None
                self.meanflow_eta = None
                self.meanflow_cfg_dropout_prob = None
                self.meanflow_v_loss_weight = None
                self.meanflow_ratio_fm = None
                self.meanflow_clamp_utgt = None
                self.meanflow_omega_min = None
                self.meanflow_omega_max = None
                self.meanflow_inference_omega = None
                self.meanflow_inference_steps = None
                self.meanflow_inference_method = None


            self.num_trans_layers = 2 if getattr(self, "NUM_TRANS_LAYERS", None) is None else self.NUM_TRANS_LAYERS
            self.clip_model_name = "ViT-L/14@336px" if getattr(self, "CLIP_MODEL_NAME", None) is None else self.CLIP_MODEL_NAME
            

        ### Input
        self.n_feats = self.SINGLE_PERSON_DIM*2 if self.is_dual_person else self.SINGLE_PERSON_DIM
        self.condition = 'text'
        self.single_person_feat_dim = self.SINGLE_PERSON_DIM

        ############################################################################################################################
        #################################################### Fixed Parameters ######################################################
        ############################################################################################################################
        self.stage = cfg.TRAIN.STAGE if getattr(self, "STAGE", None) is None else self.STAGE
        self.is_vae = cfg.model.vae if getattr(self, "IS_VAE", None) is None else self.IS_VAE
        self.debug = cfg.DEBUG if getattr(self, "DEBUG", None) is None else self.DEBUG
        self.njoints = cfg.DATASET.NJOINTS if getattr(self, "NUM_JOINTS", None) is None else self.NUM_JOINTS
        self.predict_epsilon = cfg.TRAIN.ABLATION.PREDICT_EPSILON if getattr(self, "PREDICT_EPSILON", None) is None else self.PREDICT_EPSILON
        self.test_dataset = cfg.TEST.DATASETS[0] if getattr(self, "TEST_DATASET", None) is None else self.TEST_DATASET
        self.mm_num_repeats = cfg.TEST.MM_NUM_REPEATS if getattr(self, "MM_NUM_REPEATS", None) is None else self.MM_NUM_REPEATS
        self.optim_type = cfg.TRAIN.OPTIM.TYPE if getattr(self, "OPTIM_TYPE", None) is None else self.OPTIM_TYPE
        self.optim_lr = cfg.TRAIN.OPTIM.LR if getattr(self, "OPTIM_LR", None) is None else self.OPTIM_LR
        self.loss_type = cfg.LOSS.TYPE if getattr(self, "LOSS_TYPE", None) is None else self.LOSS_TYPE
        self.lambda_prior = cfg.LOSS.LAMBDA_PRIOR if getattr(self, "LAMBDA_PRIOR", None) is None else self.LAMBDA_PRIOR
        self.metrics_dict = cfg.METRIC.TYPE if getattr(self, "METRIC_TYPES", None) is None else self.METRIC_TYPES
        self.feats2joints = datamodule.feats2joints
        self.sample_mean, self.fact, self.times = False, None, []
        # VAE type extraction
        try:
            self.vae_type = cfg.model.vae_type if getattr(self, "VAE_TYPE", None) is None else self.VAE_TYPE
        except:
            self.vae_type = cfg.model.motion_vae.target.split(".")[-1].lower().replace("vae", "") if getattr(self, "VAE_TYPE", None) is None else self.VAE_TYPE
        ###########################################################################################################################

        # Adjust model config based on single/dual person
        cfg.model.motion_vae.params.nfeats = self.SINGLE_PERSON_DIM*2 if self.is_dual_person else self.SINGLE_PERSON_DIM
        cfg.model.latent_dim = self.LATENT_DIM
        if getattr(cfg.model, "denoiser", None) is not None:
            cfg.model.denoiser.params.latent_dim = self.LATENT_DIM
        
        
        self._setup_evaluator(cfg)
        self._setup_models(cfg)
        self._setup_training(cfg)
        

    
    def train(self, mode=True):
        super().train(mode)
        if getattr(self, "experiment_v2", False):
            # Parent train() recursively enables dropout, including frozen teachers.
            for name in ("vae", "latent_denoiser", "text_encoder_frozen", "base_denoiser", "base_projector"):
                teacher = getattr(self, name, None)
                if teacher is not None:
                    if any(p.requires_grad for p in teacher.parameters()):
                        raise RuntimeError(f"v2 teacher {name} must remain frozen")
                    teacher.eval()
        return self

    def _setup_evaluator(self, cfg):
        if self.test_dataset == 'interhuman':
            self.normalizer_ih, self.evalution_wrapper_ih = MotionNormalizerTorch(), EvaluatorModelWrapper()
            self.norm_helper, self.eval_helper = MotionNormalizationHelper(self.normalizer_ih, self.single_person_feat_dim), InterHumanEvaluationHelper(self.evalution_wrapper_ih)

    def _setup_models(self, cfg):  
        if self.vae_type != "no": 
            self.vae = instantiate_from_config(cfg.model.motion_vae)
            self.vae_helper =  VAEHelper(vae=self.vae, feats2joints=getattr(self, 'feats2joints', None), latent_dim=self.latent_dim, is_dual_person=self.is_dual_person)
        if self.stage == "diffusion":
            self.text_encoder = CLIPTextEncoder(clip_model_name=self.clip_model_name, num_trans_layers=self.num_trans_layers)
            self.denoiser = instantiate_from_config(cfg.model.denoiser)
            valid_schedulers = ["flow-v", "meanflow-v", "ddpm-v", "ddpm-x", "ddpm-n"]
            if self.scheduler_type not in valid_schedulers: raise ValueError(f"SCHEDULER_TYPE must be one of {valid_schedulers}")
            if self.scheduler_type == "flow-v":
                from mld.models.flow import FlowModel, FlowSampler
                self.flow_scheduler = FlowModel(self.denoiser, schedule="linear")
                self.sampler = FlowSampler(flow_scheduler=self.flow_scheduler, denoiser=self.denoiser, guidance_scale=self.guidance_scale)
                logger.info("Using Flow Matching scheduler (velocity prediction)")
            elif self.scheduler_type == "meanflow-v":
                self.sampler = MeanFlowSampler(
                    denoiser=self.denoiser,
                    k_s=self.meanflow_k_s,
                    k_e=self.meanflow_k_e,
                    gamma=self.meanflow_gamma,
                    eta=self.meanflow_eta,
                    cfg_dropout_prob=self.meanflow_cfg_dropout_prob,
                    omega_min=self.meanflow_omega_min,
                    omega_max=self.meanflow_omega_max,
                    ratio_fm=self.meanflow_ratio_fm,
                    clamp_utgt=self.meanflow_clamp_utgt,
                    v_loss_weight=self.meanflow_v_loss_weight,
                    inference_omega=self.meanflow_inference_omega,
                    curriculum=cfg.model.meanflow.get("curriculum", "sigmoid"),
                    uncond_teacher_omega_one=bool(cfg.model.meanflow.get("uncond_teacher_omega_one", False)),
                    no_length_mask=bool(cfg.model.meanflow.get("no_length_mask", False)),
                    imf_tangent=bool(cfg.model.meanflow.get("imf_tangent", False)),
                    endpoint_gt_weight=float(cfg.model.meanflow.get("endpoint_gt_weight", 0.0)),
                    endpoint_gt_fraction=float(cfg.model.meanflow.get("endpoint_gt_fraction", 0.25)),
                    endpoint_smooth_sigma=float(cfg.model.meanflow.get("endpoint_smooth_sigma", 0.0)),
                    endpoint_smooth_channels=str(cfg.model.meanflow.get("endpoint_smooth_channels", "all")),
                    noise_scale=float(cfg.model.meanflow.get("noise_scale", 1.0)),
                    endpoint_time_fraction=float(cfg.model.meanflow.get("endpoint_time_fraction", 0.0)),
                    skeleton_project=bool(cfg.model.meanflow.get("skeleton_project", False)),
                    skel_mean=self.normalizer_ih.motion_mean, skel_std=self.normalizer_ih.motion_std,
                    endpoint_loss=str(cfg.model.meanflow.get("endpoint_loss", "mse")),
                    noise_tau=float(cfg.model.meanflow.get("noise_tau", 0.0)),
                    endpoint_feat_loss=str(cfg.model.meanflow.get("endpoint_feat_loss", "mse")),
                    endpoint_use_feat=bool(cfg.model.meanflow.get("endpoint_use_feat", True)),
                    endpoint_use_diff=bool(cfg.model.meanflow.get("endpoint_use_diff", True)),
                    smoothl1_beta=float(cfg.model.meanflow.get("smoothl1_beta", 1.0)),
                    uv_dual_head=bool(cfg.model.meanflow.get("uv_dual_head", False)),
                    endpoint_bone_weight=float(cfg.model.meanflow.get("endpoint_bone_weight", 0.0)),
                    endpoint_pv_weight=float(cfg.model.meanflow.get("endpoint_pv_weight", 0.0)),
                    endpoint_pv_beta_cm=float(cfg.model.meanflow.get("endpoint_pv_beta_cm", 1.0)),
                    lowfreq_weight=self.lowfreq_weight,
                    endpoint_fraction=cfg.DISCORD.get("ENDPOINT_FRACTION", 0.125) if self.experiment_v2 else 0.125,
                )
                logger.info(
                    "Using α-Flow/MeanFlow scheduler (ratios: k_s=%.3f, k_e=%.3f; "
                    "actual step values resolved in on_train_start, gamma=%.1f, "
                    "cfg_dropout_prob=%.2f, omega=[%.2f, %.2f], ratio_fm=%.2f, clamp_utgt=%.1f)",
                    self.meanflow_k_s_ratio,
                    self.meanflow_k_e_ratio,
                    self.meanflow_gamma,
                    self.meanflow_cfg_dropout_prob,
                    self.meanflow_omega_min,
                    self.meanflow_omega_max,
                    self.meanflow_ratio_fm,
                    self.meanflow_clamp_utgt,
                )
            else:
                from mld.models.flow import DDPMSchedulerWrapper
                self.noise_scheduler, self.scheduler = instantiate_from_config(cfg.model.noise_scheduler), instantiate_from_config(cfg.model.scheduler)
                self.sampler = DDPMSchedulerWrapper(noise_scheduler=self.noise_scheduler, scheduler=self.scheduler, denoiser=self.denoiser, guidance_scale=self.guidance_scale, prediction_type={"ddpm-v": "v_prediction", "ddpm-x": "sample", "ddpm-n": "epsilon"}[self.scheduler_type])
                logger.info(f"Using DDPM/DDIM scheduler (predicting {{'ddpm-v': 'v_prediction', 'ddpm-x': 'sample', 'ddpm-n': 'epsilon'}}[self.scheduler_type])")
            if self.vae_type in ["mld", "vposert", "actor"]: self.vae.training = False; set_requires_grad(self.vae, False)

            # DisCoRD initialization
            if hasattr(cfg, 'DISCORD') and cfg.DISCORD.ENABLE:
                logger.info("Initializing DisCoRD architecture...")

                # Get target frames from config
                target_frames = cfg.DATASET.get('MAX_FRAMES', 300)

                # Create conditional projector
                self.discord_projector = ConditionProjectorFactory.create(
                    projector_type=cfg.DISCORD.PROJECTOR_TYPE,
                    latent_dim=self.latent_dim,
                    target_frames=target_frames,
                    hidden_dim=cfg.DISCORD.get('HIDDEN_DIM', 512),
                    q_factor=cfg.DISCORD.get('Q_FACTOR', 4)
                )

                # Create text-to-condition projection layer (fixed: moved from forward to __init__)
                text_dim = 768  # CLIP text encoder output dimension
                cond_dim = cfg.DISCORD.get('HIDDEN_DIM', 512)
                if text_dim != cond_dim:
                    self.text_to_cond_proj = torch.nn.Linear(text_dim, cond_dim)
                else:
                    self.text_to_cond_proj = torch.nn.Identity()

                logger.info(f"DisCoRD projector type: {cfg.DISCORD.PROJECTOR_TYPE}")
                logger.info(f"Target frames: {target_frames}, Hidden dim: {cond_dim}")

                # Load pretrained latent diffusion for inference (generates z from text)
                if cfg.DISCORD.get('PRETRAINED_LATENT_DIFF') and cfg.DISCORD.PRETRAINED_LATENT_DIFF:
                    self._setup_latent_diffusion(cfg)
                if getattr(self, "refine_target", False):
                    self._setup_refine_base(cfg)


    def load_state_dict(self, state_dict, strict=True, *args, **kwargs):
        """2026-11-17 (latent frame-count fine-tune evaluation): AMD checkpoints also carry the ORIGINAL latent-flow weights
        (latent_denoiser.* / latent_flow_scheduler.net.*). With LATENT_KEEP=1 those keys are dropped so the latent flow loaded from
        DISCORD.PRETRAINED_LATENT_DIFF at construction is kept; every other key must still match exactly."""
        if os.environ.get('LATENT_KEEP') == '1':
            lat = ('latent_denoiser.', 'latent_flow_scheduler.net.') + (('text_encoder_frozen.',) if os.environ.get('LATENT_OWN_TEXT') == '1' else ())
            state_dict = {k: v for k, v in state_dict.items() if not k.startswith(lat)}
            res = super().load_state_dict(state_dict, strict=False)
            bad = [k for k in res.missing_keys if not k.startswith(lat)]
            if bad or res.unexpected_keys:
                raise RuntimeError(f"LATENT_KEEP load mismatch: missing={bad[:6]} unexpected={res.unexpected_keys[:6]}")
            return res
        return super().load_state_dict(state_dict, strict=strict, *args, **kwargs)

    def _setup_latent_diffusion(self, cfg):
        """Load pretrained latent diffusion model for generating z from text during inference"""
        logger.info("Loading pretrained latent diffusion for DisCoRD inference...")

        ckpt_path = cfg.DISCORD.PRETRAINED_LATENT_DIFF
        ckpt = torch.load(ckpt_path, map_location='cpu', weights_only=False)

        from mld.mld_denoiser import MldDenoiser
        config_load = cfg.DISCORD.get('PRETRAINED_LATENT_DIFF_CONFIG', None)
        diff_cfg = OmegaConf.load(config_load)

        self.latent_denoiser = MldDenoiser(
            **diff_cfg.model.denoiser.params
        )

        # Share the same text_encoder for consistent conditioning
        self.text_encoder_frozen = self.text_encoder
        if os.environ.get('LATENT_OWN_TEXT') == '1':  # 2026-11-17 (option C): the continued latent flow trained its own text-encoder adapter;
            import copy                                 # give the latent flow a separate copy so the AMD keeps its original text encoder
            self.text_encoder_frozen = copy.deepcopy(self.text_encoder)

        state_dict = ckpt.get('state_dict', ckpt)
        latent_denoiser_state = {k.replace('denoiser.', ''): v for k, v in state_dict.items() if k.startswith('denoiser.')}
        text_encoder_state = {k.replace('text_encoder.', ''): v for k, v in state_dict.items() if k.startswith('text_encoder.')}

        if latent_denoiser_state:
            # 2026-11-17 (latent frame-count fine-tune): an old length-agnostic checkpoint may lack only the zero-init frame-count head
            _miss, _unexp = self.latent_denoiser.load_state_dict(latent_denoiser_state, strict=False)
            if _unexp or any(not k.startswith('frame_count_embedding.') for k in _miss):
                raise RuntimeError(f"latent denoiser load mismatch: missing={_miss[:6]} unexpected={_unexp[:6]}")
        if text_encoder_state:
            self.text_encoder_frozen.load_state_dict(text_encoder_state, strict=True)

        # Create FlowSampler for latent diffusion
        self.latent_flow_scheduler = FlowModel(self.latent_denoiser, schedule="linear")
        self.latent_sampler = FlowSampler(
            flow_scheduler=self.latent_flow_scheduler,
            denoiser=self.latent_denoiser,
            guidance_scale=self.guidance_scale
        )

        # Freeze latent diffusion (inference only)
        set_requires_grad(self.latent_denoiser, False)
        self.latent_denoiser.eval()
        set_requires_grad(self.text_encoder_frozen, False)
        self.text_encoder_frozen.eval()
        if os.environ.get('LATENT_OWN_TEXT') == '1':  # 2026-11-20 (AMD training with a separate latent text encoder): keep the AMD's own text
            set_requires_grad(self.text_encoder, False)  # encoder frozen exactly as in GODP, where it was the same object as text_encoder_frozen
            self.text_encoder.eval()

        logger.info(f"Loaded pretrained latent diffusion from: {ckpt_path}")


    def _setup_training(self, cfg):
        assert self.optim_type.lower() == "adamw" and self.loss_type == "mld", "Only AdamW optimizer and MLD losses are supported."
        self.optimizer = AdamW(lr=self.optim_lr, params=self.parameters())
        self._losses = MetricCollection({f"losses_{s}": MLDLosses(vae=self.is_vae, mode="xyz", cfg=cfg) for s in ["train", "test", "val"]})
        self.losses = {k: self._losses[f"losses_{k}"] for k in ["train", "test", "val"]}
        self.configure_metrics()

    def _resolve_alphaflow_steps(self):
        """Compute k_s / k_e from trainer.estimated_stepping_batches and push into sampler.
        Called from on_train_start (normal path) and lazily from training_losses (safety net)."""
        if not (hasattr(self, "meanflow_k_s_ratio") and self.meanflow_k_s_ratio is not None):
            return
        if self.meanflow_k_s is not None:  # already resolved
            return

        total_steps = int(self.cfg.TRAIN.get("SCHEDULE_TOTAL_STEPS", self.trainer.estimated_stepping_batches))
        k_s = round(total_steps * self.meanflow_k_s_ratio)
        k_e = round(total_steps * self.meanflow_k_e_ratio)
        self.total_steps = total_steps
        self.meanflow_k_s = k_s
        self.meanflow_k_e = k_e
        self.sampler.k_s = k_s
        self.sampler.k_e = k_e

        steps_per_epoch = max(total_steps / self.cfg.TRAIN.END_EPOCH, 1)
        logger.info(
            "\u03b1-Flow steps resolved: total=%d "
            "| k_s_ratio=%.3f \u2192 k_s=%d (~epoch %.1f) "
            "| k_e_ratio=%.3f \u2192 k_e=%d (~epoch %.1f)",
            total_steps,
            self.meanflow_k_s_ratio, k_s, k_s / steps_per_epoch,
            self.meanflow_k_e_ratio, k_e, k_e / steps_per_epoch,
        )

    def _setup_refine_base(self, cfg):
        """Frozen full-target AMD used as the base of the deterministic corrector (residfix4 'refine')."""
        path = cfg.DISCORD.REFINE_BASE_CKPT
        state = torch.load(path, map_location='cpu', weights_only=False)['state_dict']
        sub = lambda prefix: {k[len(prefix):]: v for k, v in state.items() if k.startswith(prefix)}
        # The base was trained with the same frozen text encoder that _setup_latent_diffusion loaded; verify, then share it.
        own = self.text_encoder.state_dict()
        base_text = sub('text_encoder.')
        if set(own) != set(base_text) or any(not torch.equal(own[k].cpu(), base_text[k]) for k in own):
            raise RuntimeError("Base AMD text encoder differs from the frozen text encoder; cannot share it")
        self.base_denoiser = instantiate_from_config(cfg.model.denoiser)
        self.base_projector = ConditionProjectorFactory.create(
            projector_type=cfg.DISCORD.PROJECTOR_TYPE, latent_dim=self.latent_dim,
            target_frames=cfg.DATASET.get('MAX_FRAMES', 300), hidden_dim=cfg.DISCORD.get('HIDDEN_DIM', 512),
            q_factor=cfg.DISCORD.get('Q_FACTOR', 4))
        self.base_denoiser.load_state_dict(sub('denoiser.'), strict=True)
        self.base_projector.load_state_dict(sub('discord_projector.'), strict=True)
        for module in (self.base_denoiser, self.base_projector):
            set_requires_grad(module, False)
            module.eval()
        self.refine_base_omega = float(cfg.DISCORD.get("REFINE_BASE_OMEGA", 3.0))
        # Start as the identity correction: output == base AMD sample.
        torch.nn.init.zeros_(self.denoiser.u_head.weight)
        torch.nn.init.zeros_(self.denoiser.u_head.bias)
        self.refine_net = str(cfg.DISCORD.get("REFINE_NET", "transformer"))
        if self.refine_net == "conv":  # AMD/ConvDenoiser: small conv net that sees only the AMD output
            from mld.models.conv_denoiser import ConvDenoiser
            self.refine_conv = ConvDenoiser(feat_dim=self.n_feats * 2,
                                            channels=int(cfg.DISCORD.get("REFINE_CONV_CHANNELS", 512)))
            for module in (self.denoiser, self.discord_projector):  # unused in this mode
                set_requires_grad(module, False)
        elif self.refine_net != "transformer":
            raise ValueError("DISCORD.REFINE_NET must be transformer or conv")
        logger.info(f"Refine base (frozen full-target AMD) loaded from {path}; omega={self.refine_base_omega}")

    def on_load_checkpoint(self, checkpoint):
        """2026-11-14: resume an older checkpoint into a model with NEW output-preserving modules (dual output head,
        zero-initialised frame injection). Adds the missing weights (u_head_hi <- copy of u_head; frame_inject <- its
        zero init) and remaps the AdamW state explicitly: every existing parameter keeps its moments, u_head_hi gets a
        copy of u_head's moments, frame_inject starts with empty state. Any other mismatch is left to strict loading."""
        sd = checkpoint.get("state_dict", {})
        own = self.state_dict()
        # 2026-11-20 (AMD fine-tune with the S1 latent flow, LATENT_KEEP=1): the new frozen latent flow (+ frame-count head) and the separate
        # frozen latent text encoder add parameters AFTER the AMD's own ones, so AdamW's single group is longer than in the checkpoint.
        # Frozen parameters never carry AdamW state; every saved moment must sit on the SAME index with the same shape and be trainable.
        if os.environ.get('LATENT_KEEP') == '1' and checkpoint.get("optimizer_states"):
            params = list(self.parameters())
            for o in checkpoint["optimizer_states"]:
                if len(o["param_groups"]) != 1:
                    raise RuntimeError("expected one AdamW group")
                if len(o["param_groups"][0]["params"]) == len(params):
                    continue
                for i, st in o["state"].items():
                    if i >= len(params) or tuple(st["exp_avg"].shape) != tuple(params[i].shape) or not params[i].requires_grad:
                        raise RuntimeError(f"AdamW state index {i} does not match the new parameter list")
                n_old = len(o["param_groups"][0]["params"]); o["param_groups"][0]["params"] = list(range(len(params)))
                print(f"on_load_checkpoint: AdamW group {n_old} -> {len(params)} params; {len(o['state'])} moments kept on the same indices "
                      f"(shape-checked, all trainable)", flush=True)
        # 2026-11-14 (user, arms C/D): u/v dual head resumed from a checkpoint whose v_head was never trained (default
        # nn.Linear init, no AdamW state). v_head <- copy of the trained u_head (u_head, trunk and their AdamW moments
        # untouched, so the u output is unchanged); v_head gets NO copied moments (its AdamW state starts empty).
        # A checkpoint where v_head already has optimizer state (e.g. resuming C/D themselves) is left as is.
        if (getattr(getattr(self, "sampler", None), "uv_dual_head", False)
                and self.cfg.model.meanflow.get("v_head_init", "keep") == "copy_u"):
            names = [n for n, _ in self.named_parameters()]   # same order as self.parameters() given to AdamW
            iu = [names.index("denoiser.u_head.weight"), names.index("denoiser.u_head.bias")]
            iv = [names.index("denoiser.v_head.weight"), names.index("denoiser.v_head.bias")]
            opts = checkpoint.get("optimizer_states", [])
            if not opts or any(len(o["param_groups"][0]["params"]) != len(names) for o in opts):
                raise RuntimeError("v_head_init=copy_u needs the matching single-group AdamW state")
            if any(i not in o["state"] for o in opts for i in iu):
                raise RuntimeError("u_head has no AdamW state - parameter order does not match the checkpoint")
            if all(i not in o["state"] for o in opts for i in iv):
                for s in ("weight", "bias"):
                    sd[f"denoiser.v_head.{s}"] = sd[f"denoiser.u_head.{s}"].clone()
                print("on_load_checkpoint: v_head was untrained (no AdamW state) -> initialised as a copy of u_head; "
                      "its AdamW state starts empty", flush=True)
            else:
                print("on_load_checkpoint: v_head already trained -> kept with its AdamW state", flush=True)
        missing = [k for k in own if k not in sd]
        allowed = ("denoiser.u_head_hi.", "denoiser.frame_inject.")
        if not missing or any(not k.startswith(allowed) for k in missing):
            return
        for k in missing:
            sd[k] = (sd[k.replace("u_head_hi", "u_head")].clone() if k.startswith("denoiser.u_head_hi.")
                     else own[k].detach().cpu().clone())
        names_new = [n for n, _ in self.named_parameters()]   # same order as self.parameters() given to AdamW
        added = set(missing)
        if not added <= set(names_new):
            raise RuntimeError("New modules must only add parameters")
        names_old = [n for n in names_new if n not in added]
        old_idx = {n: i for i, n in enumerate(names_old)}
        for opt in checkpoint.get("optimizer_states", []):
            groups = opt["param_groups"]
            if len(groups) != 1 or len(groups[0]["params"]) != len(names_old):
                raise RuntimeError(f"Optimizer layout mismatch: {[len(g['params']) for g in groups]} vs {len(names_old)}")
            old_state, new_state = opt["state"], {}
            for j, n in enumerate(names_new):
                src = old_idx.get(n)
                if src is None and n.startswith("denoiser.u_head_hi."):
                    src = old_idx[n.replace("u_head_hi", "u_head")]
                if src is not None and src in old_state:
                    new_state[j] = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in old_state[src].items()}
            opt["state"] = new_state
            groups[0]["params"] = list(range(len(names_new)))
        print(f"on_load_checkpoint: added {sorted(missing)}; optimizer state remapped "
              f"({len(names_old)} -> {len(names_new)} params)", flush=True)

    def _paired_mask(self, bs, device):
        """True where z = E(x) of the row's own motion (generated-latent rows are False; jittered rows stay paired)."""
        paired = torch.ones(bs, dtype=torch.bool, device=device)
        idx = getattr(self, "_last_mix_indices", [])
        if idx:
            paired[torch.as_tensor(idx, device=device)] = False
        return paired

    @staticmethod
    def _call_denoiser(denoiser, sample, t_end, t_start, cond, lengths, omega):
        return denoiser(sample=sample, timestep=t_end, t_start=t_start, t_end=t_end, omega=omega,
                        return_velocity=False, timestep_cond=None, encoder_hidden_states=cond, lengths=lengths)[0]

    @torch.no_grad()
    def _refine_base_sample(self, text_emb, z, lengths):
        """One-step sample of the frozen AMD, exactly as its shipped inference: eps - u(eps; t=1, r=0, omega)."""
        self.base_denoiser.eval(); self.base_projector.eval()
        bs = len(lengths)
        cond = torch.cat([text_emb, self.base_projector(z)], dim=1)
        eps = torch.randn(bs, 300, self.n_feats * 2, device=z.device, dtype=torch.float)  # as reverse_sample: (300, n_feats * 2)
        one, zero = torch.ones(bs, device=z.device), torch.zeros(bs, device=z.device)
        u = self._call_denoiser(self.base_denoiser, eps, one, zero, cond, lengths, one * self.refine_base_omega)
        return (eps - u) * motion_mask(lengths, eps)

    def _refine_predict(self, base, cond, lengths):
        """Deterministic correction: constant time inputs (t = r = 0, omega = 1), input = base AMD sample."""
        if getattr(self, "refine_net", "transformer") == "conv":
            return self.refine_conv(base, motion_mask(lengths, base))
        zero = torch.zeros(len(lengths), device=base.device)
        return self._call_denoiser(self.denoiser, base, zero, zero, cond, lengths, zero + 1.0)

    def _refine_forward(self, batch, feats_ref, z, cond_feats, lengths):
        text_emb = self.text_encoder(list(batch["text"]))
        decoder_lengths = [l + 1 for l in lengths]  # t2m_eval gives every network L + 1
        base = self._refine_base_sample(text_emb, z, decoder_lengths)
        valid = motion_mask(lengths, feats_ref).float()  # supervised frames: the L valid ones
        pred = self._refine_predict(base, torch.cat([text_emb, cond_feats], dim=1), decoder_lengths) * valid
        target = (feats_ref - base) * valid
        count = valid.flatten(1).sum(1) * feats_ref.shape[-1]
        per_sample = (pred - target).square().flatten(1).sum(1) / count
        base_mse = target.square().flatten(1).sum(1) / count
        loss = per_sample.mean()
        self.log("refine/mse", loss.detach(), on_step=True, on_epoch=True, batch_size=len(z))
        self.log("refine/base_mse", base_mse.mean(), on_step=True, on_epoch=True, batch_size=len(z))
        self.log("refine/ratio", (loss.detach() / base_mse.mean().clamp_min(1e-12)), on_step=True, on_epoch=True, batch_size=len(z))
        return {"noise": target, "noise_pred": pred, "alphaflow_loss": loss, "inst_only": True, "LOSS_APPLY": [0, 0, 0]}

    def on_train_start(self):
        """PL hook: called once before the first training batch.
        Resolves α-Flow curriculum step values from trainer.estimated_stepping_batches."""
        if self.scheduler_type != "meanflow-v":
            return
        self._resolve_alphaflow_steps()

    
    # ======================================== 
    # Core Training Methods
    # ========================================
    
    def train_vae_forward(self, batch):
        """VAE training forward pass"""
        feats_ref = batch["motion"]
        lengths = [i + 1 for i in batch["length"]]
        
        if self.test_dataset == 'interhuman': feats_ref = self.norm_helper.normalize(feats_ref) 
        
        # Randomly choose first or second half if not dual person
        if not self.is_dual_person: feats_ref = feats_ref[..., :self.single_person_feat_dim] if np.random.rand() < 0.5 else feats_ref[..., self.single_person_feat_dim:]
            
        # VAE encoding and decoding
        motion_z, dist_m = self.vae.encode(feats_ref, lengths)
        feats_rst = self.vae.decode(motion_z, lengths)

        # Re-encode reconstructed motion
        recons_z, dist_rm = self.vae.encode(feats_rst, lengths)
        
        # Convert to joints
        joints_rst, joints_ref = self.feats2joints(feats_rst), self.feats2joints(feats_ref)
        
        # Create distribution reference
        mu_ref, scale_ref  = torch.zeros_like(dist_m.loc), torch.ones_like(dist_m.scale)
        dist_ref = torch.distributions.Normal(mu_ref, scale_ref)
       
        # Apply mask
        min_len = min(feats_ref.shape[1], feats_rst.shape[1])
        masks_ih = lengths_to_mask(torch.tensor(lengths), feats_ref.device)
        
        feats_ref, feats_rst = feats_ref * masks_ih.unsqueeze(-1), feats_rst * masks_ih.unsqueeze(-1)
        
        # Reshape joints based on feature dimension
        joints_ref, joints_rst = [x.reshape(feats_ref.shape[0], -1, {self.single_person_feat_dim * 2: 44, self.single_person_feat_dim: 22}[feats_ref.shape[-1]], 3) for x in (joints_ref, joints_rst)]
        
        rs_set = {
            "m_ref": feats_ref[:, :min_len, :],  "m_rst": feats_rst[:, :min_len, :], # [bn, len, feat_dim]
            "lat_m": motion_z.permute(1, 0, 2),  "lat_rm": recons_z.permute(1, 0, 2), # [len, bn, latent_dim]
            "joints_ref": joints_ref,  "joints_rst": joints_rst,  # [bn, len, njoints, 3]
            "dist_m": dist_m, "dist_ref": dist_ref,
            "mask": masks_ih.int().unsqueeze(-1).expand(-1, -1, 2).unsqueeze(-1),  # [bn, len, 2, 1]
            "dual_person": self.is_dual_person, "LOSS_APPLY": [self.APPLY_INTERLOSS, self.APPLY_GEOLOSS, self.APPLY_SKELOLOSS],
        }
        return rs_set
    
    def train_diffusion_forward(self, batch):
        """Diffusion training forward pass"""

        # DisCoRD branch: work in motion space instead of latent space
        if hasattr(self.cfg, 'DISCORD') and self.cfg.DISCORD.ENABLE:
            return self._discord_forward(batch)

        # Original latent space diffusion/flow training
        feats_ref, lengths = batch["motion"].clone().detach(), batch["length"]
        
        # Encode motion with VAE
        with torch.no_grad():
            feats_ref = self.norm_helper.normalize(feats_ref)
            z = self.vae_helper.encode_motion(feats_ref, lengths)

        if self.scheduler_type == "meanflow-v":
            texts = batch["text"]
            text_pair = [""] * len(texts) + list(texts)
            text_pair_emb = self.text_encoder(text_pair)
            uncond_emb, cond_emb = text_pair_emb.chunk(2)

            mf_outputs = self.sampler.training_losses(
                x1=z,
                cond_emb=cond_emb,
                uncond_emb=uncond_emb,
                current_step=self.global_step,
            )
            result = {
                "noise": mf_outputs["target_v"],
                "noise_pred": mf_outputs["model_pred_u"],
                "alphaflow_loss": mf_outputs["alphaflow_loss"],
                "inst_only": True,
                "LOSS_APPLY": [0, 0, 0],
            }
            if mf_outputs["model_pred_v"] is not None:
                result["noise_pred_aux"] = mf_outputs["model_pred_v"]
                result["meanflow_v_loss_weight"] = mf_outputs["v_loss_weight"]
            return result
        else:
            # Prepare text conditioning
            text = apply_classifier_free_guidance(batch["text"], uncond_prob=self.guidance_uncodp, uncond_token="")
            cond_emb = self.text_encoder(text)

            # Add noise using sampler
            noisy_latents, target, timesteps, noise_init = self.sampler.add_noise(z, None)

            # Predict model output
            model_pred = self.denoiser(sample=noisy_latents, timestep=timesteps, timestep_cond=None, encoder_hidden_states=cond_emb)[0]

            predicted_x0 = self.sampler.predicted_origin(model_pred, noise_init, noisy_latents, timesteps)

        feats_pred = self.vae_helper.decode_motion(predicted_x0, lengths)
        feats_prior = self.vae_helper.decode_motion(z, lengths)
        feats_pred = self.norm_helper.denormalize(feats_pred)
        feats_prior = self.norm_helper.denormalize(feats_prior)

        seq_mask = lengths_to_mask(torch.tensor(lengths).to(z.device), device=z.device)
        feats_pred = feats_pred * seq_mask.unsqueeze(-1)
        feats_prior = feats_prior * seq_mask.unsqueeze(-1)

        skele_pred = self.feats2joints(feats_pred)
        skele_prior = self.feats2joints(feats_prior)

        skele_pred, skele_prior = filter_timestep(skele_pred, timesteps, self.TS_THRESHOLD if hasattr(self, "TIME_STEP_THRESHOLD") else 1), filter_timestep(skele_prior, timesteps, self.TS_THRESHOLD if hasattr(self, "TIME_STEP_THRESHOLD") else 1)
        
        # Prepare result set
        n_set = {
            "noise": target, "noise_pred": model_pred,
            "joints_rst": skele_pred, "joints_ref": skele_prior,
            "m_rst": feats_pred, "m_ref": feats_prior,
            "mask": lengths_to_mask(torch.tensor(lengths).to(z.device), device=z.device).int().unsqueeze(-1).expand(-1, -1, 2).unsqueeze(-1),
            "LOSS_APPLY": [self.APPLY_INTERLOSS, self.APPLY_GEOLOSS, self.APPLY_SKELOLOSS] if self.APPLY_DIFF_IH == 'True' else [0, 0, 0],
        }
        
        if not self.predict_epsilon:
            n_set["pred"] = model_pred
            n_set["latent"] = target if self.scheduler_type == "meanflow-v" else z
        
        return n_set

    def _discord_forward(self, batch):
        """DisCoRD training forward pass: apply Flow Matching in original motion space

        Core approach:
        1. Use frozen VAE encoder to extract condition (high semantic)
        2. Project low-frequency latent to high-frequency frame-level via conditional projector
        3. Apply Flow Matching in original motion space (not latent space)
        4. Generate smooth, detail-rich motion sequences
        """
        feats_ref = batch["motion"].clone().detach()  # [bs, T, feat_dim]
        lengths = batch["length"]

        # 1. Normalize (consistent with original flow)
        with torch.no_grad():
            feats_ref = self.norm_helper.normalize(feats_ref)

            # Preserve rsample() semantics; eval disables teacher dropout only.
            if self.experiment_v2:
                self.vae.eval()
            # 2. Use frozen VAE to extract condition (no gradient update)
            z = self.vae_helper.encode_motion(feats_ref, lengths)  # [bs, n_tokens, latent_dim]
        # 2026-11-20 (user: AMD fine-tune on S1-style z): SDEdit-paired rows (stay paired with their GT motion; 0 = off = GODP behaviour)
        z, _sd_count = sdedit_paired_latents(
            self, z, batch["text"], lengths,
            self.cfg.DISCORD.get("SDEDIT_PROB", 0.0) if self.training else 0.0,
            self.cfg.DISCORD.get("SDEDIT_T0", 0.7), self.cfg.DISCORD.get("SDEDIT_STEPS", 4),
            self.cfg.SEED_VALUE, self.global_step,
        )
        if self.training:
            self.log("mix/sdedit_fraction", _sd_count / len(z), on_step=True, on_epoch=True, batch_size=len(z))
        z, self._last_mix_count = mix_generated_latents(
            self, z, batch["text"], lengths,
            self.cfg.DISCORD.get("GENERATED_LATENT_PROB", 0.0) if self.training else 0.0,
            self.cfg.SEED_VALUE, self.global_step,
        )
        self.log("mix/generated_fraction", self._last_mix_count / len(z),
                 on_step=True, on_epoch=True, batch_size=len(z))
        if self.experiment_v2:
            z, jitter_stats = paired_latent_jitter(
                z, self.cfg.DISCORD.get("PAIRED_JITTER_STD"),
                self.jitter_probability if self.training else 0.0,
                self.jitter_amplitude, self.cfg.SEED_VALUE, self.global_step, self.global_rank,
            )
            self.log("mix/paired_fraction", jitter_stats["count"] / len(z), on_step=True, on_epoch=True, batch_size=len(z))
            self.log("mix/paired_delta_rms", jitter_stats["delta_rms"], on_step=True, on_epoch=True, batch_size=len(z))
        # Anchor pilot: the VAE was trained with lengths+1 and t2m_eval decodes the inference anchor with
        # lengths+1; ANCHOR_LENGTH_OFFSET=1 makes the training anchor identical (encoding z is unchanged).
        anchor_off = int(self.cfg.DISCORD.get("ANCHOR_LENGTH_OFFSET", 0))
        anchor = frozen_anchor(self.vae_helper, z, [l + anchor_off for l in lengths]) if self.residual_target else None
        flow_target = target_coordinates(feats_ref, anchor, lengths)
        len_mask = lengths_to_mask(torch.tensor(lengths), device=feats_ref.device).unsqueeze(-1).expand(-1, 300, 1)
        #z = z[..., :32] if np.random.rand() > 0.5 else z[..., 32:]  # individual to two person

        # 3. Conditional projection: latent -> frame-level condition
        cond_feats = self.discord_projector(z) #* len_mask  # [bs, T, hidden_dim]

        if self.refine_target:
            return self._refine_forward(batch, feats_ref, z, cond_feats, lengths)

        if self.scheduler_type == "meanflow-v":
            texts = batch["text"]
            text_pair = [""] * len(texts) + list(texts)
            text_pair_emb = self.text_encoder(text_pair)
            uncond_text_emb, cond_text_emb = text_pair_emb.chunk(2)

            combined_cond = torch.cat([cond_text_emb, cond_feats], dim=1)
            combined_uncond = torch.cat([uncond_text_emb, cond_feats], dim=1)
            if self.cfg.DISCORD.get("NO_TEXT", False):  # residfix4: decoder sees z only (as DisCoRD)
                combined_cond = combined_uncond = cond_feats

            mf_outputs = self.sampler.training_losses(
                x1=flow_target,
                cond_emb=combined_cond,
                uncond_emb=combined_uncond,
                lengths=lengths,
                current_step=self.global_step,
                seq_mask=len_mask,
                paired=self._paired_mask(len(z), z.device),
            )
            for name, value in mf_outputs["diagnostics"].items():
                self.log("flow/" + name, value.float(), on_step=True, on_epoch=True, batch_size=len(z))
            result = {
                "noise": mf_outputs["target_v"] * len_mask,
                "noise_pred": mf_outputs["model_pred_u"] * len_mask,
                "alphaflow_loss": mf_outputs["alphaflow_loss"],
                "inst_only": True,
                "LOSS_APPLY": [0, 0, 0],
            }
            if mf_outputs["model_pred_v"] is not None:
                result["noise_pred_aux"] = mf_outputs["model_pred_v"] * len_mask
                result["meanflow_v_loss_weight"] = mf_outputs["v_loss_weight"]
            return result
        else:
            # 4. Prepare text condition (consistent with original flow)
            text = apply_classifier_free_guidance(
                batch["text"],
                uncond_prob=self.guidance_uncodp,
                uncond_token=""
            )
            text_emb = self.text_encoder(text)  # [bs, seq_len, text_dim]

            # 5. Add noise in original motion space (KEY!)
            noisy_motion, target, timesteps, noise_init = self.sampler.add_noise(feats_ref, None)

            # 6. Denoiser prediction (in motion space)
            combined_cond = torch.cat([text_emb, cond_feats], dim=1)  # [bs, seq_len + T, hidden_dim]
            model_pred = self.denoiser(
                sample=noisy_motion,
                timestep=timesteps,
                timestep_cond=None,
                encoder_hidden_states=combined_cond,
                lengths=lengths,
            )[0]

            # 7. Calculate predicted x0 (for geometric loss)
            predicted_x0 = self.sampler.predicted_origin(model_pred, noise_init, noisy_motion, timesteps)

        predicted_x0, feats_ref = self.norm_helper.denormalize(predicted_x0), self.norm_helper.denormalize(feats_ref) # Denormalize for geometric loss
        
        # 8. Convert to skeleton (consistent with original flow)
        # Note: directly in motion space, no VAE decode needed
        #skele_pred = self.feats2joints(predicted_x0)
        #skele_prior = self.feats2joints(feats_ref)

        # Filter timesteps
        #skele_pred = filter_timestep(skele_pred, timesteps, self.TS_THRESHOLD)
        #skele_prior = filter_timestep(skele_prior, timesteps, self.TS_THRESHOLD)

        # 9. Prepare result set
        n_set = {
            "noise": target * len_mask,
            "noise_pred": model_pred * len_mask,
            #"joints_rst": skele_pred,
            #"joints_ref": skele_prior,
            "m_rst": predicted_x0* len_mask, "m_ref": feats_ref* len_mask,  # Provide denormalized motion for loss calculation
            "mask": lengths_to_mask(torch.tensor(lengths).to(feats_ref.device), device=feats_ref.device)
                .int().unsqueeze(-1).expand(-1, -1, 2).unsqueeze(-1),
            "LOSS_APPLY": [self.APPLY_INTERLOSS, self.APPLY_GEOLOSS, self.APPLY_SKELOLOSS]
                if self.APPLY_DIFF_IH == 'True' else [0, 0, 0],
        }

        if not self.predict_epsilon:
            n_set["pred"] = model_pred
            n_set["latent"] = target if self.scheduler_type == "meanflow-v" else feats_ref  # In motion space, "latent" is the original motion

        return n_set


    # ========================================
    # Evaluation Methods
    # ========================================
    
    def t2m_eval(self, batch):
        """Text-to-motion evaluation"""
        texts, motions, lengths = batch["text"], batch["motion"].detach().clone(), [i + 1 for i in batch["length"]]
        motions, start = self.norm_helper.normalize(motions), time.time()
        if self.trainer.datamodule.is_mm: texts, motions, lengths = texts * self.mm_num_repeats, motions.repeat_interleave(self.mm_num_repeats, dim=0), lengths * self.mm_num_repeats
        
        if self.stage in ['diffusion']:
            if self.scheduler_type == "meanflow-v":
                text_emb = self.text_encoder(texts)
                sample_num_steps = self.meanflow_inference_steps
                sample_method = self.meanflow_inference_method
                sample_cfg_scale = None
                sample_omega = self.meanflow_inference_omega
            else:
                uncond_tokens = [""] * len(texts)
                uncond_tokens.extend(texts)
                text_emb = self.text_encoder(uncond_tokens)
                sample_num_steps = self.num_steps
                sample_method = self.flow_method
                sample_cfg_scale = self.guidance_scale
                sample_omega = None
            
            # DisCoRD branch: work in motion space with latent conditioning
            if hasattr(self.cfg, 'DISCORD') and self.cfg.DISCORD.ENABLE:
                with torch.no_grad():
                    if hasattr(self, 'latent_sampler'):
                        # Use pretrained latent diffusion to generate z from text (no GT motion needed)
                        latent_uncond_tokens = [""] * len(texts)
                        latent_uncond_tokens.extend(texts)
                        text_emb_frozen = self.text_encoder_frozen(latent_uncond_tokens)
                        latent_dim_tuple = (self.latent_dim[0], self.latent_dim[-1] * 2)  # dual person
                        z_dual = self.latent_sampler.reverse_sample(
                            encoder_hidden_states=text_emb_frozen,
                            latent_dim=latent_dim_tuple,
                            num_steps=self.num_steps,
                            method=self.flow_method,
                            cfg_scale=self.guidance_scale,
                            lengths=lengths
                        )
                    else:
                        if self.experiment_v2:
                            raise RuntimeError("v2 inference cannot encode GT: latent sampler missing")
                        # Fallback: use VAE encoder on GT motion
                        z_dual = self.vae_helper.encode_motion(motions, lengths)  # [bs, 16, 64]
                    cond_feats = self.discord_projector(z_dual)  # [bs, 300, 768]
                
                if self.scheduler_type == "meanflow-v":
                    combined_cond = torch.cat([text_emb, cond_feats], dim=1)  # [bs, seq_len+300, 768]
                    if self.cfg.DISCORD.get("NO_TEXT", False):
                        combined_cond = cond_feats
                else:
                    # Prepare combined condition (duplicate for CFG)
                    cond_feats_cfg = torch.cat([cond_feats, cond_feats], dim=0)  # [bs*2, 300, 768]
                    combined_cond = torch.cat([text_emb, cond_feats_cfg], dim=1)  # [bs*2, seq_len+300, 768]
                # Generate in motion space
                motion_dim = (300, self.n_feats)
                if self.refine_target:
                    with torch.no_grad():
                        base = self._refine_base_sample(text_emb, z_dual, lengths)
                        correction = self._refine_predict(base, combined_cond, lengths)
                        # corrections are supervised on the L valid frames only (lengths here are L + 1)
                        feats_rst = base + correction * motion_mask([l - 1 for l in lengths], base)
                elif self.scheduler_type == "meanflow-v":
                    feats_rst = self.sampler.reverse_sample(
                        encoder_hidden_states=combined_cond,
                        latent_dim=motion_dim,
                        num_steps=sample_num_steps,
                        method=sample_method,
                        lengths=lengths,
                        omega=sample_omega,
                    )
                else:
                    feats_rst = self.sampler.reverse_sample(
                        encoder_hidden_states=combined_cond,
                        latent_dim=motion_dim,
                        num_steps=sample_num_steps,
                        method=sample_method,
                        cfg_scale=sample_cfg_scale,
                        lengths=lengths
                    )
                anchor = frozen_anchor(self.vae_helper, z_dual, lengths) if self.residual_target else None
                feats_rst = motion_coordinates(feats_rst, anchor, lengths)
            else:
                # Original latent-space generation
                latent_dim_tuple = (self.latent_dim[0], self.latent_dim[-1] if self.is_dual_person else 2 * self.latent_dim[-1])
                if self.scheduler_type == "meanflow-v":
                    z = self.sampler.reverse_sample(
                        encoder_hidden_states=text_emb,
                        latent_dim=latent_dim_tuple,
                        num_steps=sample_num_steps,
                        method=sample_method,
                        omega=sample_omega,
                    )
                else:
                    z = self.sampler.reverse_sample(
                        encoder_hidden_states=text_emb,
                        latent_dim=latent_dim_tuple,
                        num_steps=sample_num_steps,
                        method=sample_method,
                        cfg_scale=sample_cfg_scale
                    )
                with torch.no_grad(): feats_rst = self.vae_helper.decode_motion(z, lengths)
        
        elif self.stage in ['vae']: 
            z = self.vae_helper.encode_motion(motions, lengths)
            with torch.no_grad(): feats_rst = self.vae_helper.decode_motion(z, lengths)
        
        self.times.append(time.time() - start)
        mask = lengths_to_mask(torch.tensor(lengths), device=motions.device).unsqueeze(-1).expand(-1, 300, 1)
        feats_rst, motions = feats_rst*mask, motions*mask

        # Apply Gaussian smoothing on feats_rst BEFORE converting to joint coordinates.
        # This ensures joints_rst (used by ACCEL metric) is derived from smoothed features.
        endpoint_sigma = float(self.cfg.model.meanflow.get("endpoint_smooth_sigma", 0.0)) if self.stage == "diffusion" else 0.0
        if endpoint_sigma:
            from mld.utils.alphaflow_features import valid_frame_gaussian
            # Deployed filter of the smooth-endpoint arms (lengths are L+1 here; only the L true frames enter
            # the filter). It replaces the legacy all-frame Gaussian - no second smoothing.
            feats_rst = valid_frame_gaussian(feats_rst, [l - 1 for l in lengths], endpoint_sigma,
                                             str(self.cfg.model.meanflow.get("endpoint_smooth_channels", "all")))
        else:
            feats_rst = self.eval_helper._apply_gaussian_filter(feats_rst, sigma=1)
        feats_rst = feats_rst * mask  # re-mask after filtering
        if self.stage == "diffusion" and bool(self.cfg.model.meanflow.get("skeleton_project", False)):
            from mld.utils.alphaflow_features import skeleton_project  # deployed skeleton-consistent output layer
            feats_rst = skeleton_project(feats_rst, [l - 1 for l in lengths], self.normalizer_ih.motion_mean,
                                         self.normalizer_ih.motion_std) * mask

        joints_rst, joints_ref = self.feats2joints(feats_rst), self.feats2joints(motions)
        motions, feats_rst = self.norm_helper.denormalize(motions), self.norm_helper.denormalize(feats_rst)
        


        result = self.eval_helper.postprocess_eval_results(motions=motions, feats_rst=feats_rst, joints_ref=joints_ref, joints_rst=joints_rst, texts=texts, batch_texts=batch["text"], lengths=lengths, batch_lengths=batch["length"], is_mm=self.trainer.datamodule.is_mm, mm_num_repeats=self.mm_num_repeats)
        result["render_predictions"] = self.experiment_v2
        return result
    


    
    # ========================================
    # Main Training Loop
    # ========================================
    
    def allsplit_step(self, split: str, batch, batch_idx):
        """Unified training/validation/test step"""
        if split in ["train", "val"]:
            rs_set = self.train_vae_forward(batch) if self.stage == "vae" else self.train_diffusion_forward(batch) if self.stage == "diffusion" else (_ for _ in ()).throw(ValueError(f"Not support this stage {self.stage!r}!"))
            if self.stage == "vae": rs_set["lat_t"] = rs_set["lat_m"]
            loss = self.losses[split].update(rs_set)
            if loss is None: raise ValueError("Loss is None")
        if split in ["val", "test"]:
            if hasattr(self, 'metrics') and hasattr(self.metrics, 'reset_batch_flag'): self.metrics.reset_batch_flag()
            rs_set = self.t2m_eval(batch)
            metrics_dicts = ['MMMetrics'] if self.trainer.datamodule.is_mm else self.metrics_dict
            if 'TemosMetric' in metrics_dicts:
                phase, dataset_name = split if split != "val" else "eval", eval(f"self.cfg.{(split if split != 'val' else 'eval').upper()}.DATASETS")[0].lower()
                if dataset_name not in ["humanml3d", "kit", "interhuman"]: raise TypeError("APE and AVE metrics only support humanml3d, kit, and interhuman datasets")
            else: dataset_name = self.cfg.TEST.DATASETS[0].lower()
            self.metrics.update(rs_set, batch, dataset_name=dataset_name)
        return (rs_set["joints_rst"], batch["length"]) if split in ["test"] else loss
