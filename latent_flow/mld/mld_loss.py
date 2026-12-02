import numpy as np
import torch
import torch.nn as nn
from torchmetrics import Metric
import os

from mld.data.loss_utils import KLLoss, GeometricLoss, InterLoss
from mld.models.train_utils import split_motion_components
from mld.mld_align import vf_loss_vqvae, vf_loss_vqvae_v2

class MLDLosses(Metric):
    """MLD Loss - Motion Latent Diffusion Loss Calculator"""

    # GLOBAL_JOINT_WEIGHT = 0
    # INTER_LOSS_WEIGHT = 0
    # GEO_LOSS_WEIGHT= 0

    INTER_FINEGRAINED_WEIGHT = {'RO': 0.01, 'JA': 3, 'DM': 3} # [0.01, 3, 3]
    GEO_FINEGRAINED_WEIGHT= {"VEL": 30, "BL": 10, "FC": 30, "POSE": 0, "TR": 0} # [30, 10, 30, 0, 0] when set as 0, it would appear in monitor

    FG_LOSS = True  # Whether to use fine-grained loss components

    VAE_ALIGN = os.getenv('VAE_ALIGN') == "True"  # Whether to use VQ-VAE feature alignment
    VAE_ALIGN_WEIGHT = 0.01

    def __init__(self, vae, mode, cfg, score_net=None):
        super().__init__(dist_sync_on_step=cfg.LOSS.DIST_SYNC_ON_STEP)
        self.vae_type = cfg.TRAIN.ABLATION.VAE_TYPE
        self.mode = mode
        self.cfg = cfg
        self.score_net = score_net
        self.predict_epsilon = cfg.TRAIN.ABLATION.PREDICT_EPSILON
        self.stage = cfg.TRAIN.STAGE
        
        # Load alignment configuration
        if self.VAE_ALIGN:
            self.align_config = self._load_align_config(cfg)
        
        self._initialize_loss_states()
        self._configure_loss_functions()

        self.NUM_JOINTS_SINGLE_PERSON = 22
        self.NUM_JOINTS_DUAL_PERSON = 44
        self.GEOMETRIC_LOSS_TYPE = "l2"

    def _initialize_loss_states(self):
        losses = []
        if self.stage in ['diffusion']:
            losses.extend(["recons_joints", "inst_loss", "x_loss", 
                           'Inter_DM', 'Inter_JA', 'Inter_RO',
                          'GA_VEL', 'GA_BL', 'GA_FC', 'GA_POSE', 'GA_TR', 'GB_VEL', 'GB_BL', 'GB_FC', 'GB_POSE', 'GB_TR'])
            if self.cfg.LOSS.LAMBDA_PRIOR != 0.0:
                losses.append("prior_loss")
        if self.stage in ['vae']:
            losses.extend(["recons_feature", "recons_verts", "recons_joints", "recons_limb", 
                           "recons_jointsvel", "recons_jointsrot", "recons_fc",
                           "gen_feature", "gen_joints", "kl_motion",
                          'Inter_DM', 'Inter_JA', 'Inter_RO',
                          'GA_VEL', 'GA_BL', 'GA_FC', 'GA_POSE', 'GA_TR', 'GB_VEL', 'GB_BL', 'GB_FC', 'GB_POSE', 'GB_TR'])
            if self.VAE_ALIGN: losses.append("genvae_align")
        if self.stage not in ['vae', 'diffusion']:
            raise ValueError(f"Stage {self.stage} not supported")
        losses.append("total")
        for loss in losses:
            self.add_state(loss, default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("count", torch.tensor(0), dist_reduce_fx="sum")
        self.losses = losses

    def _load_align_config(self, cfg):
        """Load alignment loss configuration from cfg"""
        if not hasattr(cfg.LOSS, 'VAE_ALIGN'):
            # Default: use v1 (original)
            return {'version': 'v1'}
        
        align_cfg = cfg.LOSS.VAE_ALIGN
        config = {
            'version': align_cfg.get('VERSION', 'v1'),
            'methods': [],
            'weights': [],
            'params': {}
        }
        
        if config['version'] == 'v2' and hasattr(align_cfg, 'METHODS'):
            for method_cfg in align_cfg.METHODS:
                config['methods'].append(method_cfg['name'])
                config['weights'].append(method_cfg['weight'])
                config['params'][method_cfg['name']] = method_cfg.get('params', {})
        
        return config
    
    def _configure_loss_functions(self):
        self._losses_func = {}
        self._params = {}
        loss_configs = {
            'inst': (nn.MSELoss(reduction='mean'), 1.0),
            'x': (nn.MSELoss(reduction='mean'), 1.0),
            'prior': (nn.MSELoss(reduction='mean'), self.cfg.LOSS.LAMBDA_PRIOR),
            'kl': (KLLoss(), self.cfg.LOSS.LAMBDA_KL) if self.cfg.LOSS.LAMBDA_KL != 0.0 else (None, 0),
            'recons': (nn.SmoothL1Loss(reduction='mean'), self.cfg.LOSS.LAMBDA_REC),
            'gen': (nn.SmoothL1Loss(reduction='mean'), self.cfg.LOSS.LAMBDA_GEN),
            'latent': (nn.SmoothL1Loss(reduction='mean'), self.cfg.LOSS.LAMBDA_LATENT)
        }
        for loss in self.losses:
            loss_type = loss.split('_')[0]
            if loss_type in loss_configs and loss_configs[loss_type][0]:
                self._losses_func[loss] = loss_configs[loss_type][0]
                self._params[loss] = loss_configs[loss_type][1]
                if loss.endswith('joints'):
                    self._params[loss] = self.cfg.LOSS.LAMBDA_JOINT

    def update(self, rs_set):
        self.INTER_LOSS_WEIGHT, self.GEO_LOSS_WEIGHT, self.GLOBAL_JOINT_WEIGHT = rs_set.get('LOSS_APPLY', (0.0, 0.0, 0.0))
        
        total: float = 0.0
        self.interloss_manager = InterLoss(self.GEOMETRIC_LOSS_TYPE, self.NUM_JOINTS_SINGLE_PERSON, weights=self.INTER_FINEGRAINED_WEIGHT)
        self.loss_a_manager = GeometricLoss(self.GEOMETRIC_LOSS_TYPE, self.NUM_JOINTS_SINGLE_PERSON, "A", weights=self.GEO_FINEGRAINED_WEIGHT)
        self.loss_b_manager = GeometricLoss(self.GEOMETRIC_LOSS_TYPE, self.NUM_JOINTS_SINGLE_PERSON, "B", weights=self.GEO_FINEGRAINED_WEIGHT)
        total += self._compute_geometric_and_interaction_losses(rs_set)
        total += self._compute_global_joint_loss(rs_set['joints_rst'], rs_set['joints_ref'])


        if self.stage == "vae":
            if self.FG_LOSS:
                motion_mrst = rs_set['m_rst']
                motion_mref = rs_set['m_ref']
                joints_mrst, joints_vel_mrst, joints_rot_mrst, joints_fc_mrst = split_motion_components(motion_mrst)
                joints_mref, joints_vel_mref, joints_rot_mref, joints_fc_mref = split_motion_components(motion_mref)
                #total += self._update_loss("recons_joints", joints_mrst, joints_mref)
                getattr(self, "recons_jointsvel").__iadd__(self._update_loss("recons_jointsvel", joints_vel_mrst, joints_vel_mref).detach())
                getattr(self, "recons_jointsrot").__iadd__(self._update_loss("recons_jointsrot", joints_rot_mrst, joints_rot_mref).detach())
                getattr(self, "recons_fc").__iadd__(self._update_loss("recons_fc", joints_fc_mrst, joints_fc_mref).detach())
                
            total += self._update_loss("recons_feature", rs_set['m_rst'], rs_set['m_ref'])
            total += self._update_loss("kl_motion", rs_set['dist_m'], rs_set['dist_ref'])

            if self.VAE_ALIGN:
                if self.align_config['version'] == 'v1':
                    # Original cosine similarity loss
                    va_loss = self.VAE_ALIGN_WEIGHT * vf_loss_vqvae(rs_set['vf_latent'], rs_set['vf_aux'])
                else:
                    # New multi-method alignment loss
                    va_loss, components = vf_loss_vqvae_v2(
                        rs_set['vf_latent'], 
                        rs_set['vf_aux'],
                        loss_config=self.align_config,
                        return_components=True,
                        score_net=self.score_net
                    )
                    va_loss = self.VAE_ALIGN_WEIGHT * va_loss
                    
                    # Track individual components for monitoring
                    for name, value in components.items():
                        comp_name = f'align_{name}'
                        if not hasattr(self, comp_name):
                            self.add_state(comp_name, default=torch.tensor(0.0), dist_reduce_fx="sum")
                        getattr(self, comp_name).__iadd__(value.cpu().detach())
                
                getattr(self, "genvae_align").__iadd__(va_loss.detach())
                total += va_loss
            
        
        if self.stage == "diffusion":
            if self.predict_epsilon:
                total += self._update_loss("inst_loss", rs_set['noise_pred'], rs_set['noise'])
            else:
                total += self._update_loss("x_loss", rs_set['pred'], rs_set['latent'])
            if self.cfg.LOSS.LAMBDA_PRIOR != 0.0:
                total += self._update_loss("prior_loss", rs_set['noise_prior'], rs_set['dist_m1'])
        
        self.total += total.detach()
        self.count += 1
        return total

    def _compute_geometric_and_interaction_losses(self, rs_set):
        prediction, target, mask = rs_set['joints_rst'], rs_set['joints_ref'], rs_set['mask']
        timestep_mask = torch.ones_like(prediction[..., 0, 0, 0])
        num_joints = prediction.shape[-2]
        
        if num_joints == self.NUM_JOINTS_DUAL_PERSON:
            self.interloss_manager.forward(prediction, target, mask, timestep_mask)
            self._update_loss_components('Inter', ['DM', 'JA', 'RO'], self.interloss_manager.losses)
            self.loss_a_manager.forward(prediction[..., :self.NUM_JOINTS_SINGLE_PERSON, :], 
                                       target[..., :self.NUM_JOINTS_SINGLE_PERSON, :], mask[..., 0, :], timestep_mask)
            self.loss_b_manager.forward(prediction[..., self.NUM_JOINTS_SINGLE_PERSON:, :], 
                                       target[..., self.NUM_JOINTS_SINGLE_PERSON:, :], mask[..., 0, :], timestep_mask)
            self._update_loss_components('GA', ['VEL', 'BL', 'FC', 'POSE', 'TR'], self.loss_a_manager.losses, 'A')
            self._update_loss_components('GB', ['VEL', 'BL', 'FC', 'POSE', 'TR'], self.loss_b_manager.losses, 'B')
            return (self.INTER_LOSS_WEIGHT * self.interloss_manager.losses["total"] + 
                   self.GEO_LOSS_WEIGHT * (self.loss_a_manager.losses["A"] + self.loss_b_manager.losses["B"]))
        elif num_joints == self.NUM_JOINTS_SINGLE_PERSON:
            self.loss_a_manager.forward(prediction, target, mask[..., 0, :], timestep_mask)
            self._update_loss_components('GA', ['VEL', 'BL', 'FC', 'POSE', 'TR'], self.loss_a_manager.losses, 'A')
            return self.GEO_LOSS_WEIGHT * self.loss_a_manager.losses["A"]
        else:
            raise ValueError(f"Unexpected number of joints: {num_joints}")

    def _compute_global_joint_loss(self, pred_joints, target_joints):
        loss_a = self._update_loss("recons_joints", pred_joints[..., :22, :], target_joints[..., :22, :])
        if pred_joints.shape[-2] == 44:
            loss_b = self._update_loss("recons_joints", pred_joints[..., 22:, :], target_joints[..., 22:, :])
        elif pred_joints.shape[-2] == 22:
            loss_b = 0.0
        else:
            raise ValueError(f"Unexpected number of joints for global joint loss: {pred_joints.shape[-2]}")
        return (loss_a + loss_b) * self.GLOBAL_JOINT_WEIGHT


    def _update_loss_components(self, prefix, components, loss_dict, suffix=''):
        for comp in components:
            key = comp if not suffix else f"{comp}_{suffix}"
            getattr(self, f'{prefix}_{comp}').__iadd__(loss_dict[key].detach())

    def compute(self, split):
        count = getattr(self, "count")
        return {loss: getattr(self, loss) / count for loss in self.losses}

    def _update_loss(self, loss: str, outputs, inputs):
        val = self._losses_func[loss](outputs, inputs)
        getattr(self, loss).__iadd__(val.detach())
        return self._params[loss] * val

    def loss2logname(self, loss: str, split: str):
        if loss == "total":
            return f"{loss}/{split}"
        loss_type, name = loss.split("_")
        return f"{loss_type}/{name}/{split}"
