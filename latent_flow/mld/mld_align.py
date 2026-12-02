import os  # release patch
from  mld.models.vq_vae.model import RVQVAE
import torch.nn as nn
import torch
import torch.nn.functional as F
from os.path import join as pjoin


from mld.models.vq_vae.get_opt import get_opt
import wandb

# ============================================================================
# Score Network for KSD-DSM
# ============================================================================

class ScoreNetwork(nn.Module):
    """
    Score Network for estimating ∇log p_σ(z) of smoothed teacher distribution
    Used in KSD-DSM alignment method
    """
    def __init__(self, latent_dim=512, hidden_dim=524):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(latent_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, latent_dim)
        )
        # Xavier initialization for stability
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)
    
    def forward(self, z):
        """Returns score function ∇log p(z)"""
        return self.net(z)


def dsm_loss(score_net, teacher_samples, sigma=0.1):
    """
    Denoising Score Matching loss
    Trains score network to estimate gradients of smoothed distribution
    
    Args:
        score_net: Score Network
        teacher_samples: Teacher latents [N, F]
        sigma: Noise scale for smoothing  # {0.05, 0.1, 0.2, 0.3}
    """
    epsilon = torch.randn_like(teacher_samples) * sigma
    z_noisy = teacher_samples + epsilon
    score_pred = score_net(z_noisy)
    target = -epsilon / sigma
    return F.mse_loss(score_pred, target)


def ksd_dsm(z, aux, score_net, sigma=0.1, bandwidth='median',
            update_score=True, mini_batch_size=256, dsm_weight=0.1):
    """
    Kernel Stein Discrepancy with Denoising Score Matching
    Provides gradient-based navigation for discrete-continuous alignment
    
    Args:
        z: Student latents [B, S, F]
        aux: Teacher latents [B, S, F]
        score_net: Score Network for gradient estimation
        sigma: DSM noise scale  # {0.05, 0.1, 0.2, 0.3}
        bandwidth: RBF kernel bandwidth  # {'median', 0.5, 1.0, 2.0}
        update_score: Whether to train score network  # {True, False}
        mini_batch_size: Batch size for O(N²) reduction  # {128, 256, 512, 1024}
        dsm_weight: Weight for DSM auxiliary loss  # {0.0, 0.05, 0.1, 0.2}
    
    Returns:
        total_loss: KSD + DSM loss
        loss_dict: Individual components
    """
    B, S, F = z.shape
    z_flat = z.reshape(B * S, F)
    aux_flat = aux.reshape(B * S, F)
    
    # 1. DSM loss (train score network)
    dsm_loss_val = torch.tensor(0.0, device=z.device)
    if update_score and score_net.training:
        dsm_loss_val = dsm_loss(score_net, aux_flat, sigma)
    
    # 2. Mini-batch sampling (reduce O(N²) to O(M²))
    N = z_flat.shape[0]
    if N > mini_batch_size:
        indices = torch.randperm(N, device=z.device)[:mini_batch_size]
        z_sample = z_flat[indices]
    else:
        z_sample = z_flat
    
    # 3. Compute score function
    score_z = score_net(z_sample)
    
    # 4. RBF kernel
    dists = torch.cdist(z_sample, z_sample, p=2)
    if bandwidth == 'median':
        bandwidth = torch.median(dists[dists > 0]).clamp(min=1e-6)
    k_base = torch.exp(-dists**2 / (2 * bandwidth**2))
    
    # 5. Stein kernel (simplified: only score product term)
    score_prod = torch.matmul(score_z, score_z.T)
    k_stein = k_base * score_prod

    h_sq= bandwidth**2
    d = z_sample.size(-1)
    diff = z_sample.unsqueeze(1) - z_sample.unsqueeze(0)  # [M, M, F]

    # Term 2 & 3: s(x)^T ∇_y k + ∇_x k^T s(y)
    # For RBF: ∇_y k = k * (x-y)/h²
    k_grad_coeff = k_base.unsqueeze(-1) / h_sq  # [M, M, 1]
    term2 = torch.sum(score_z.unsqueeze(1) * diff * k_grad_coeff, dim=-1)  # [M, M]
    term3 = torch.sum(diff * k_grad_coeff * score_z.unsqueeze(0), dim=-1)  # [M, M]
    
    # Term 4: Tr(∇_x ∇_y k)
    # For RBF: Tr(∇_x ∇_y k) = k * (d/h² - ||x-y||²/h⁴)
    trace_term = k_base * (d / h_sq - dists**2 / (h_sq**2))  # [M, M]

    
    k_stein += 0.1*trace_term #term2 + term3 + trace_term

    # 6. KSD = E[k_stein]
    ksd_val = k_stein.mean()
    total_loss = ksd_val + dsm_weight * dsm_loss_val
    wandb.log({'KSD_term1': ksd_val.item(), 'KSD_term4': (0.1*trace_term).mean().item(), 'DSM Loss': dsm_loss_val.item(),})
    
    return total_loss, {'ksd': ksd_val, 'dsm': dsm_loss_val}


class VQFeatureExtractor(nn.Module):
    def __init__(self, latent_dim):
        super(VQFeatureExtractor, self).__init__()
        self.latent_dim = [32]
        self.vqvae = self.load_vqvae()
        self.cache = dict()  # 用于缓存已经计算过的特征
        ## spatial temporal compression to latent dimension
        self.vf_proj = nn.Sequential(
            nn.Linear(75, self.latent_dim[0]),
            nn.GELU(),
            nn.Linear(self.latent_dim[0], self.latent_dim[0]),
        )

    def load_vqvae(self):
        vq_opt = get_opt(os.path.join(os.environ.get('INTERMASK_VQ_DIR', '../checkpoints/intermask_vq'), 'opt.txt'), 'cuda')
        vqvae = RVQVAE(vq_opt,
                12,
                vq_opt.nb_code,
                vq_opt.code_dim,
                vq_opt.code_dim,
                vq_opt.down_t,
                vq_opt.stride_t,
                vq_opt.width,
                vq_opt.depth,
                vq_opt.dilation_growth_rate,
                vq_opt.vq_act,
                vq_opt.vq_norm)
        ckpt = torch.load(pjoin(os.environ.get('INTERMASK_VQ_DIR', '../checkpoints/intermask_vq'), 'model', 'best_fid.tar'),
                        map_location='cpu')
        model_key = 'vq_model' if 'vq_model' in ckpt else 'net'
        vqvae.load_state_dict(ckpt[model_key], True)
        vqvae.eval()
        vqvae.cuda()
        print(f'Loading VQ Model ')

        for p in vqvae.parameters():
            p.requires_grad = False
        return vqvae

    def extract_vq_features(self, batch):
        # 初始化结果列表
        results = []

        # 遍历 batch['name'] 中的每个元素
        for i, name in enumerate(batch['name']):
            # 去掉 '_swap' 后的部分作为唯一键
            cache_key = name.split('_swap')[0]

            # 检查缓存
            if cache_key in self.cache:
                results.append(self.cache[cache_key])
            else:
                # 如果缓存中没有，则生成并存储
                feats_ref = batch['motion'][i:i+1][..., :262]
                lengths = batch['length'][i:i+1]
                self.vqvae.eval()
                with torch.no_grad():
                    x_in = self.vqvae.preprocess(feats_ref)
                    x_encoder = self.vqvae.encoder(x_in) # [64, 512, 75]
                    x_quantized, code_idx, commit_loss, perplexity = self.vqvae.quantizer(x_encoder.reshape(1, 512, -1), sample_codebook_temp=0.5) # x_quantized: [64, 512, 75] (self, x, sample_codebook_temp=0.):
                    hres_constraint_latent = x_quantized[..., -75:]
                    self.cache[cache_key] = hres_constraint_latent
                    results.append(hres_constraint_latent)
        results = torch.stack(results, dim=0).squeeze(1).cuda()
        results = self.vf_proj(results).permute(0, 2, 1)
        return results
    
    def proj_latent(self, latent):
        projected = self.vf_proj(latent.permute(0, 2, 1))
        return projected

def vf_loss_vqvae(
    z_projected, aux, margin_mcos: float = 0.5, margin_mdms: float = 0.25
):
    # 归一化以计算余弦相似度
    z_norm_mcos = F.normalize(z_projected, p=2, dim=-1)
    aux_norm_mcos = F.normalize(aux, p=2, dim=-1)

    # 逐元素点积计算点对点余弦相似度
    # (B, S, F) * (B, S, F) -> (B, S, F) --sum--> (B, S)
    pointwise_cosine_sim = torch.sum(z_norm_mcos * aux_norm_mcos, dim=-1)

    # 应用 ReLU 和 margin
    # 原文公式是 ReLU(1 - m1 - sim)，这里我们用 ReLU(m1 - sim)，效果一样
    loss_mcos = (margin_mcos - pointwise_cosine_sim).relu().mean()

    # --- 3. 计算边际距离矩阵相似度损失 (L_mdms) ---

    # 同样使用归一化后的特征
    # 改变形状以进行矩阵乘法: (B, S, F)
    z_norm_mdms = z_projected
    aux_norm_mdms = aux

    # 计算各自的距离矩阵 (通过批量矩阵乘法 bmm)
    # (B, S, F) @ (B, F, S) -> (B, S, S)
    dist_matrix_z = torch.bmm(z_norm_mdms, z_norm_mdms.transpose(1, 2))
    dist_matrix_aux = torch.bmm(aux_norm_mdms, aux_norm_mdms.transpose(1, 2))

    # 计算两个距离矩阵的差异，应用 ReLU 和 margin
    loss_mdms = (torch.abs(dist_matrix_z - dist_matrix_aux) - margin_mdms).relu().mean()

    #return loss_mcos, loss_mdms
    return loss_mcos


def calculate_adaptive_weight(
    loss_a: torch.Tensor,
    loss_b: torch.Tensor,
    shared_parameters: list,
    epsilon: float = 1e-6,
) -> torch.Tensor:
    """
    计算用于平衡 loss_b 的自适应权重。
    权重 = ||grad(loss_a)|| / ||grad(loss_b)||

    Args:
        loss_a (torch.Tensor): 基准损失 (如重建损失 L_rec)。
        loss_b (torch.Tensor): 需要被加权的损失 (如 VF 损失 L_vf)。
        shared_parameters (list): 两个损失共同影响的模型参数列表。
                                  通常是编码器的最后一层参数。
        epsilon (float): 防止除以零的小常数。

    Returns:
        torch.Tensor: 一个标量张量，代表 loss_b 的自适应权重。
                      这个权重已经 detach()，不会计入梯度图。
    """
    # 1. 计算 loss_a 对共享参数的梯度
    # retain_graph=True 是必须的，因为我们需要对计算图进行两次反向传播
    grad_a = torch.autograd.grad(loss_a, shared_parameters, retain_graph=True)[0]

    # 2. 计算 loss_b 对共享参数的梯度
    grad_b = torch.autograd.grad(loss_b, shared_parameters, retain_graph=True)[0]

    # 3. 计算两个梯度的L2范数 (即梯度向量的长度)
    norm_a = torch.norm(grad_a)
    norm_b = torch.norm(grad_b)

    # 4. 计算自适应权重
    # detach() 是必须的，我们不希望权重本身成为训练的一部分
    weight = (norm_a / (norm_b + epsilon)).detach()

    # 可以选择性地限制权重的范围，防止极端情况
    weight = torch.clamp(weight, 0.0, 1e4)

    return weight


# ============================================================================
# Alignment Loss Registry System
# ============================================================================

class AlignmentLossRegistry:
    """对齐损失函数注册器"""
    _registry = {}
    
    @classmethod
    def register(cls, name):
        def decorator(func):
            cls._registry[name] = func
            return func
        return decorator
    
    @classmethod
    def get(cls, name):
        return cls._registry.get(name)
    
    @classmethod
    def list_available(cls):
        return list(cls._registry.keys())


# ============================================================================
# Alignment Loss Functions (Variants A, B, C, D)
# ============================================================================

@AlignmentLossRegistry.register('energy_distance')
def energy_distance_loss(z_student, z_teacher, **kwargs):
    """
    方案A: 能量距离对齐损失
    
    理论: ED²(P,Q) = 2E[||X-Y||] - E[||X-X'||] - E[||Y-Y'||]
    优势: 充要条件 ED=0 ⟺ P=Q, 无需额外参数
    
    Args:
        z_student: [B, S, F] Student潜在特征
        z_teacher: [B, S, F] Teacher潜在特征
    Returns:
        loss: 标量张量
    """
    # 展平序列维度 [B, S, F] -> [B*S, F]
    z_s = z_student.reshape(-1, z_student.size(-1))
    z_t = z_teacher.reshape(-1, z_teacher.size(-1))
    
    # 计算三个距离项
    cross_dist = torch.cdist(z_s, z_t).mean()
    student_dist = torch.cdist(z_s, z_s).mean()
    teacher_dist = torch.cdist(z_t, z_t).mean()
    
    # 能量距离公式
    ed = 2 * cross_dist - student_dist - teacher_dist
    return ed


@AlignmentLossRegistry.register('mmd_rbf')
def mmd_rbf_loss(z_student, z_teacher, bandwidth='median', **kwargs):
    """
    方案B: 最大均值差异（RBF核）
    
    理论: MMD²(P,Q) = E[k(X,X')] + E[k(Y,Y')] - 2E[k(X,Y)]
    优势: 核化能量距离，捕捉非线性关系
    
    Args:
        z_student: [B, S, F]
        z_teacher: [B, S, F]
        bandwidth: 'median' 或 float
    """
    z_s = z_student.reshape(-1, z_student.size(-1))
    z_t = z_teacher.reshape(-1, z_teacher.size(-1))
    
    # 自动带宽选择（中位数启发式）
    if bandwidth == 'median':
        all_z = torch.cat([z_s, z_t], 0)
        dists = torch.cdist(all_z, all_z)
        bandwidth = torch.median(dists[dists > 0])
    
    # RBF核函数
    def rbf_kernel(X, Y, bw):
        dist_sq = torch.cdist(X, Y).pow(2)
        return torch.exp(-dist_sq / (2 * bw**2))
    
    K_ss = rbf_kernel(z_s, z_s, bandwidth).mean()
    K_tt = rbf_kernel(z_t, z_t, bandwidth).mean()
    K_st = rbf_kernel(z_s, z_t, bandwidth).mean()
    
    return K_ss + K_tt - 2 * K_st


@AlignmentLossRegistry.register('contrastive')
def contrastive_alignment_loss(z_student, z_teacher, temperature=0.1, **kwargs):
    """
    方案C: 对比学习对齐损失（InfoNCE风格）
    
    理论: 正样本吸引，负样本排斥
    优势: 增强判别性，防止模式崩塌
    
    Args:
        z_student: [B, S, F]
        z_teacher: [B, S, F]
        temperature: 温度参数，越小越硬
    """
    B, S, feat_dim = z_student.shape
    
    # 归一化并沿序列维度平均 [B, S, F] -> [B, F]
    z_s = F.normalize(z_student.mean(dim=1), dim=-1)
    z_t = F.normalize(z_teacher.mean(dim=1), dim=-1)
    
    # 相似度矩阵 [B, B]
    sim_matrix = torch.mm(z_s, z_t.T) / temperature
    
    # 对角线是正样本
    labels = torch.arange(B, device=z_student.device)
    
    # 双向对比损失
    loss_s2t = F.cross_entropy(sim_matrix, labels)
    loss_t2s = F.cross_entropy(sim_matrix.T, labels)
    
    return (loss_s2t + loss_t2s) / 2


@AlignmentLossRegistry.register('hierarchical')
def hierarchical_alignment_loss(
    student_feats_list, 
    teacher_feats_list, 
    base_loss='mmd_rbf',
    **kwargs
):
    """
    方案D: 分层对齐损失
    
    理论: 多尺度特征对齐，全局+局部
    优势: 防止只匹配表面特征
    
    Args:
        student_feats_list: list of [B, S, F_i]
        teacher_feats_list: list of [B, S, F_i]
        base_loss: 用于每层的基础损失函数名
    """
    base_loss_fn = AlignmentLossRegistry.get(base_loss)
    if base_loss_fn is None:
        raise ValueError(f"Unknown base loss: {base_loss}")
    
    losses = []
    for s_feat, t_feat in zip(student_feats_list, teacher_feats_list):
        loss = base_loss_fn(s_feat, t_feat, **kwargs)
        losses.append(loss)
    
    # 均匀权重（可扩展为自适应权重）
    return sum(losses) / len(losses)


@AlignmentLossRegistry.register('ksd_dsm')
def ksd_dsm_loss(z_student, z_teacher, score_net=None, **kwargs):
    """
    方案E: KSD with DSM (Kernel Stein Discrepancy with Denoising Score Matching)
    
    理论: 使用Score Network估计梯度场，通过KSD测量分布差异
    优势: 适用于离散-连续对齐，提供梯度导航
    
    Args:
        z_student: [B, S, F] Student潜在特征
        z_teacher: [B, S, F] Teacher潜在特征
        score_net: Score Network用于梯度估计
        **kwargs: 包含 sigma, bandwidth, update_score, mini_batch_size, dsm_weight
    
    Returns:
        loss: 总损失 (KSD + DSM)
        
    Note: This returns the loss directly, not a dict. The dict is handled in vf_loss_vqvae_v2
    """
    if score_net is None:
        raise ValueError("score_net is required for ksd_dsm alignment method")
    
    total_loss, _ = ksd_dsm(z_student, z_teacher, score_net, **kwargs)
    return total_loss


# ============================================================================
# Unified Interface Function
# ============================================================================

def vf_loss_vqvae_v2(
    z_projected, 
    aux, 
    loss_config=None,
    return_components=False,
    score_net=None
):
    """
    新版对齐损失，支持多方案组合
    
    Args:
        z_projected: Student潜在特征 [B, S, F]
        aux: Teacher潜在特征 [B, S, F]
        loss_config: dict, 例如:
            {
                'methods': ['mmd_rbf', 'contrastive'],
                'weights': [0.5, 0.5],
                'params': {
                    'mmd_rbf': {'bandwidth': 'median'},
                    'contrastive': {'temperature': 0.1}
                }
            }
        return_components: 是否返回各组件损失
        score_net: Score Network for KSD-DSM method
    
    Returns:
        loss: 总损失
        components: dict (可选) 各组件损失
    """
    if loss_config is None:
        # 默认配置：使用MMD
        loss_config = {
            'methods': ['mmd_rbf'],
            'weights': [1.0],
            'params': {}
        }
    
    total_loss = 0.0
    components = {}
    
    for method, weight in zip(loss_config['methods'], loss_config['weights']):
        params = loss_config['params'].get(method, {})
        
        # Special handling for ksd_dsm which returns sub-components
        if method == 'ksd_dsm':
            if score_net is None:
                raise ValueError("score_net is required for ksd_dsm alignment method")
            
            # Filter out initialization-only parameters
            runtime_params = {k: v for k, v in params.items() 
                            if k not in ['hidden_dim', 'score_lr', 'score_net_path']}
            
            # Call ksd_dsm directly to get sub-components
            loss, sub_dict = ksd_dsm(z_projected, aux, score_net, **runtime_params)
            total_loss += weight * loss
            
            # Track sub-components separately
            components['ksd'] = sub_dict['ksd'].detach()
            components['dsm'] = sub_dict['dsm'].detach()
        else:
            # Normal alignment methods
            loss_fn = AlignmentLossRegistry.get(method)
            if loss_fn is None:
                raise ValueError(f"Unknown alignment method: {method}")
            
            loss = loss_fn(z_projected, aux, **params)
            total_loss += weight * loss
            components[method] = loss.detach()
    
    if return_components:
        return total_loss, components
    return total_loss
