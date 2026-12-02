import random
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

from mld.utils.config import instantiate_from_config
from mld import mld_denoiser, mld_vae
from mld.mld_loss import MLDLosses
from mld.models.flow import FlowModel, FlowSampler
from mld.models.base import BaseModel
from mld.models.model_helpers import (
    CLIPTextEncoder, VAEHelper, MotionNormalizationHelper, InterHumanEvaluationHelper,
    apply_classifier_free_guidance, set_requires_grad, filter_timestep
)
from mld.data.utils import lengths_to_mask, MotionNormalizerTorch, MotionNormalizer
from mld.data.base import EvaluatorModelWrapper

from mld.mld_align import VQFeatureExtractor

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

    VAE_ALIGN = os.getenv('VAE_ALIGN') == "True"  # Whether to use VQ-VAE feature alignment

    APPLY_INTERLOSS = 1e-3     # 1e-3                
    APPLY_GEOLOSS = 0       # 1e-5         
    APPLY_SKELOLOSS = 0     # 0        
    

    ### Diffusion parameters
    APPLY_DIFF_IH = 'True'  # Whether to apply inter-human loss during diffusion training
    TS_THRESHOLD = 0.25       # Time step threshold for diffusion loss computation
    SCHEDULER_TYPE = "flow-v"  # Options: "flow-v", "ddpm-v", "ddpm-x", "ddpm-n"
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
        assert self.SCHEDULER_TYPE in ["flow-v", "ddpm-x", "ddpm-v", "ddpm-n"], "SCHEDULER_TYPE must be 'flow-v', 'ddpm-x', 'ddpm-v', or 'ddpm-n'"
        assert self.VAE_ALIGN in [True, False], "VAE_ALIGN must be True or False"
        


        # Enforce Hardcoded Parameters
        self.latent_dim = self.LATENT_DIM


        if self.cfg.TRAIN.STAGE == "diffusion":
            ### Scheduler
            self.num_steps = self.NUM_STEPS  
            self.scheduler_type = self.SCHEDULER_TYPE
            self.guidance_scale = self.GUIDANCE_SCALE
            self.flow_method = 'rk4' if getattr(self, "FLOW_METHOD", None) is None else self.FLOW_METHOD
            self.do_classifier_free_guidance = self.guidance_scale > 1.0
            self.guidance_uncodp = cfg.model.guidance_uncondp if getattr(self, "GUIDANCE_UNCOND_PROB", None) is None else self.GUIDANCE_UNCOND_PROB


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
        

    
    def _setup_evaluator(self, cfg):
        if self.test_dataset == 'interhuman':
            self.normalizer_ih, self.evalution_wrapper_ih = MotionNormalizerTorch(), EvaluatorModelWrapper()
            self.norm_helper, self.eval_helper = MotionNormalizationHelper(self.normalizer_ih, self.single_person_feat_dim), InterHumanEvaluationHelper(self.evalution_wrapper_ih)

    def _setup_models(self, cfg):  
        if self.vae_type != "no": 
            if self.VAE_ALIGN: 
                self.vq_feature_extractor = VQFeatureExtractor(self.latent_dim)
                print("Using VQ-VAE feature alignment for MLD VAE.")
                
                # Initialize Score Network for KSD-DSM if enabled
                self.score_net = None
                if hasattr(cfg.LOSS, 'VAE_ALIGN') and cfg.LOSS.VAE_ALIGN.ENABLED and cfg.LOSS.VAE_ALIGN.VERSION == 'v2':
                    for method in cfg.LOSS.VAE_ALIGN.METHODS:
                        if method['name'] == 'ksd_dsm':
                            from mld.mld_align import ScoreNetwork
                            hidden_dim = method['params'].get('hidden_dim', 256)
                            self.score_net = ScoreNetwork(latent_dim=512, hidden_dim=hidden_dim)
                            
                            # Try to load pretrained weights
                            score_ckpt = method['params'].get('score_net_path', None)
                            if score_ckpt and os.path.exists(score_ckpt):
                                self.score_net.load_state_dict(torch.load(score_ckpt))
                                logger.info(f"Loaded Score Network from {score_ckpt}")
                            else:
                                logger.info("Initialized new Score Network for KSD-DSM")
                            break
            else:
                self.score_net = None
                
            self.vae = instantiate_from_config(cfg.model.motion_vae)
            self.vae_helper =  VAEHelper(vae=self.vae, feats2joints=getattr(self, 'feats2joints', None), latent_dim=self.latent_dim, is_dual_person=self.is_dual_person)
        if self.stage == "diffusion":
            self.text_encoder = CLIPTextEncoder(clip_model_name=self.clip_model_name, num_trans_layers=self.num_trans_layers)
            self.denoiser = instantiate_from_config(cfg.model.denoiser)
            valid_schedulers = ["flow-v", "ddpm-v", "ddpm-x", "ddpm-n"]
            if self.scheduler_type not in valid_schedulers: raise ValueError(f"SCHEDULER_TYPE must be one of {valid_schedulers}")
            if self.scheduler_type == "flow-v":
                from mld.models.flow import FlowModel, FlowSampler
                self.flow_scheduler = FlowModel(self.denoiser, schedule="linear")
                self.sampler = FlowSampler(flow_scheduler=self.flow_scheduler, denoiser=self.denoiser, guidance_scale=self.guidance_scale)
                logger.info("Using Flow Matching scheduler (velocity prediction)")
            else:
                from mld.models.flow import DDPMSchedulerWrapper
                self.noise_scheduler, self.scheduler = instantiate_from_config(cfg.model.noise_scheduler), instantiate_from_config(cfg.model.scheduler)
                self.sampler = DDPMSchedulerWrapper(noise_scheduler=self.noise_scheduler, scheduler=self.scheduler, denoiser=self.denoiser, guidance_scale=self.guidance_scale, prediction_type={"ddpm-v": "v_prediction", "ddpm-x": "sample", "ddpm-n": "epsilon"}[self.scheduler_type])
                logger.info(f"Using DDPM/DDIM scheduler (predicting {{'ddpm-v': 'v_prediction', 'ddpm-x': 'sample', 'ddpm-n': 'epsilon'}}[self.scheduler_type])")
            if self.vae_type in ["mld", "vposert", "actor"]: self.vae.training = False; set_requires_grad(self.vae, False)

    def _setup_training(self, cfg):
        assert self.optim_type.lower() == "adamw" and self.loss_type == "mld", "Only AdamW optimizer and MLD losses are supported."
        
        # Separate learning rate for Score Network if using KSD-DSM
        if hasattr(self, 'score_net') and self.score_net is not None:
            score_lr = None
            for method in cfg.LOSS.VAE_ALIGN.METHODS:
                if method['name'] == 'ksd_dsm':
                    score_lr = method['params'].get('score_lr', self.optim_lr)
                    break
            
            self.optimizer = AdamW([
                {'params': [p for n, p in self.named_parameters() 
                            if 'score_net' not in n], 
                 'lr': self.optim_lr},
                {'params': self.score_net.parameters(), 
                 'lr': score_lr}
            ])
            logger.info(f"Using separate LR for Score Network: {score_lr}")
        else:
            # 2026-11-17 (option C): the new frame-count head is kept OUT of the original param group so the resumed AdamW state
            # (latent_fid4.50, epoch 774) loads unchanged; it is added as a second group in on_train_start.
            _base = [p for n, p in self.named_parameters() if 'frame_count_embedding' not in n]
            _head = [p for n, p in self.named_parameters() if 'frame_count_embedding' in n]
            if _head and os.environ.get('FC_HEAD_IN_OPT') == '1':  # resuming our own checkpoint: its optimizer state already has the head group
                self.optimizer = AdamW([{'params': _base, 'lr': self.optim_lr}, {'params': _head, 'lr': float(os.environ.get('FC_HEAD_LR', '1e-4'))}])
            else:
                self.optimizer = AdamW(lr=self.optim_lr, params=_base)
            
        self._losses = MetricCollection({f"losses_{s}": MLDLosses(vae=self.is_vae, mode="xyz", cfg=cfg, score_net=getattr(self, 'score_net', None)) for s in ["train", "test", "val"]})
        self.losses = {k: self._losses[f"losses_{k}"] for k in ["train", "test", "val"]}
        self.configure_metrics()

    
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
        motion_z, dist_m, latent_pre = self.vae.encode(feats_ref, lengths, return_latent_pre=True)
        if self.VAE_ALIGN: vf_latent = self.vq_feature_extractor.extract_vq_features(batch)#; motionz_prj = self.vq_feature_extractor.proj_latent(motion_z)
        feats_rst = self.vae.decode(motion_z, lengths)

        # Re-encode reconstructed motion
        #recons_z, dist_rm = self.vae.encode(feats_rst, lengths)
        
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
            #"lat_m": motion_z.permute(1, 0, 2),  "lat_rm": recons_z.permute(1, 0, 2), # [len, bn, latent_dim]
            "joints_ref": joints_ref,  "joints_rst": joints_rst,  # [bn, len, njoints, 3]
            "dist_m": dist_m, "dist_ref": dist_ref,
            "mask": masks_ih.int().unsqueeze(-1).expand(-1, -1, 2).unsqueeze(-1),  # [bn, len, 2, 1]
            "dual_person": self.is_dual_person, "LOSS_APPLY": [self.APPLY_INTERLOSS, self.APPLY_GEOLOSS, self.APPLY_SKELOLOSS],
            "vf_latent": latent_pre.permute(1, 0, 2) if self.VAE_ALIGN else None, "vf_aux": vf_latent if self.VAE_ALIGN else None, 
        }
        return rs_set
    
    def on_train_start(self):
        heads = [p for n, p in self.named_parameters() if 'frame_count_embedding' in n]
        if heads and len(self.trainer.optimizers[0].param_groups) == 1:
            self.trainer.optimizers[0].add_param_group({'params': heads, 'lr': float(os.environ.get('FC_HEAD_LR', '1e-4'))})
            logger.info(f"frame-count head added as param group 2 ({sum(p.numel() for p in heads)} params)")

    def load_state_dict(self, state_dict, strict=True, *args, **kwargs):
        """2026-11-17 (option C): resuming latent_fid4.50 into a model with the new zero-init frame-count head."""
        res = super().load_state_dict(state_dict, strict=False)
        bad = [k for k in res.missing_keys if 'frame_count_embedding' not in k and not k.startswith('vq_feature_extractor.')]  # frozen metric feature extractor, loaded from its own file in __init__, never saved in latent_fid4.50
        logger.info(f"load_state_dict: missing {len(res.missing_keys)} (frame_count/vq_feature_extractor allowed), unexpected {len(res.unexpected_keys)}")
        if strict and (bad or res.unexpected_keys):
            raise RuntimeError(f"state_dict mismatch: missing={bad[:6]} unexpected={res.unexpected_keys[:6]}")
        return res

    def train_diffusion_forward(self, batch):
        """Diffusion training forward pass"""
        feats_ref, lengths = batch["motion"].clone().detach(), batch["length"]
        
        # Encode motion with VAE
        with torch.no_grad():
            feats_ref = self.norm_helper.normalize(feats_ref)
            z = self.vae_helper.encode_motion(feats_ref, lengths)
        
        # Prepare text conditioning
        text = apply_classifier_free_guidance(batch["text"], uncond_prob=self.guidance_uncodp, uncond_token="")
        cond_emb = self.text_encoder(text)
        
        # Add noise using sampler
        noisy_latents, target, timesteps, noise_init = self.sampler.add_noise(z, None)
        
        # Predict model output
        model_pred = self.denoiser( sample=noisy_latents, timestep=timesteps, timestep_cond=None, encoder_hidden_states=cond_emb, lengths=[0 if (self.training and random.random() < float(os.environ.get('LEN_DROP_P', '0'))) else int(l) + 1 for l in lengths])[0]  # 2026-11-18: LEN_DROP_P -> null length 0 (length CFG). 2026-11-17: frame count = L+1 (decode length); ignored unless frame_count_cond
        
  
        predicted_x0 = self.sampler.predicted_origin(model_pred, noise_init, noisy_latents, timesteps)
        skele_pred = self.vae_helper.latents_to_skeleton(predicted_x0, lengths)    
        skele_prior = self.vae_helper.latents_to_skeleton(z, lengths)

        skele_pred, skele_prior = filter_timestep(skele_pred, timesteps, self.TS_THRESHOLD if hasattr(self, "TIME_STEP_THRESHOLD") else 1), filter_timestep(skele_prior, timesteps, self.TS_THRESHOLD if hasattr(self, "TIME_STEP_THRESHOLD") else 1)
        
        # Prepare result set
        n_set = {
            "noise": target, "noise_pred": model_pred,
            "joints_rst": skele_pred, "joints_ref": skele_prior,
            "mask": lengths_to_mask(torch.tensor(lengths).to(z.device), device=z.device).int().unsqueeze(-1).expand(-1, -1, 2).unsqueeze(-1),
            "LOSS_APPLY": [self.APPLY_INTERLOSS, self.APPLY_GEOLOSS, self.APPLY_SKELOLOSS] if self.APPLY_DIFF_IH == 'True' else [0, 0, 0],
        }
        
        if not self.predict_epsilon:
            n_set["pred"] = model_pred
            n_set["latent"] = z
        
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
            uncond_tokens = [""] * len(texts); uncond_tokens.extend(texts); text_emb = self.text_encoder(uncond_tokens)
            latent_dim_tuple = (self.latent_dim[0], self.latent_dim[-1] if self.is_dual_person else 2 * self.latent_dim[-1])
            z = self.sampler.reverse_sample(encoder_hidden_states=text_emb, latent_dim=latent_dim_tuple, num_steps=self.num_steps, method=self.flow_method, cfg_scale=self.guidance_scale, lengths=lengths)
        elif self.stage in ['vae']: z = self.vae_helper.encode_motion(motions, lengths)
        with torch.no_grad(): feats_rst = self.vae_helper.decode_motion(z, lengths)
        self.times.append(time.time() - start)
        joints_rst, joints_ref = self.feats2joints(feats_rst), self.feats2joints(motions)
        motions, feats_rst = self.norm_helper.denormalize(motions), self.norm_helper.denormalize(feats_rst)
        return self.eval_helper.postprocess_eval_results(motions=motions, feats_rst=feats_rst, joints_ref=joints_ref, joints_rst=joints_rst, texts=texts, batch_texts=batch["text"], lengths=lengths, batch_lengths=batch["length"], is_mm=self.trainer.datamodule.is_mm, mm_num_repeats=self.mm_num_repeats)
    
    # ========================================
    # Main Training Loop
    # ========================================
    
    def allsplit_step(self, split: str, batch, batch_idx):
        """Unified training/validation/test step"""
        if split in ["train", "val"]:
            rs_set = self.train_vae_forward(batch) if self.stage == "vae" else self.train_diffusion_forward(batch) if self.stage == "diffusion" else (_ for _ in ()).throw(ValueError(f"Not support this stage {self.stage!r}!"))
            #if self.stage == "vae": rs_set["lat_t"] = rs_set["lat_m"]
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
