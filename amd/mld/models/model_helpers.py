"""
Helper functions for MLD model
包含文本编码、skeleton转换、数据预处理等辅助功能
"""
import os
import torch
import clip
from torch import nn
from scipy.ndimage import gaussian_filter1d


def set_requires_grad(nets, requires_grad=False):
    """
    Set requires_grad for all the networks.

    Args:
        nets (nn.Module | list[nn.Module]): A list of networks or a single network.
        requires_grad (bool): Whether the networks require gradients or not
    """
    if not isinstance(nets, list):
        nets = [nets]
    for net in nets:
        if net is not None:
            for param in net.parameters():
                param.requires_grad = requires_grad


class CLIPTextEncoder(nn.Module):
    """CLIP-based text encoder with additional transformer layers"""
    
    def __init__(self, clip_model_name="ViT-L/14@336px", num_trans_layers=2):
        super().__init__()
        
        # Load CLIP model
        clip_model, _ = clip.load(clip_model_name, device="cpu", jit=False,
                                 download_root=os.environ.get("CLIP_CACHE_DIR"))
        self.token_embedding = clip_model.token_embedding
        self.clip_transformer = clip_model.transformer
        self.positional_embedding = clip_model.positional_embedding
        self.ln_final = clip_model.ln_final
        self._dtype = clip_model.dtype
        
        # Additional transformer layers
        clipTransEncoderLayer = nn.TransformerEncoderLayer(
            d_model=768,
            nhead=8,
            dim_feedforward=2048,
            dropout=0.1,
            activation="gelu",
            batch_first=True)
        self.clipTransEncoder = nn.TransformerEncoder(
            clipTransEncoderLayer,
            num_layers=num_trans_layers)
        self.clip_ln = nn.LayerNorm(768)
        
        # Freeze CLIP weights
        set_requires_grad(self.clip_transformer, False)
        set_requires_grad(self.token_embedding, False)
        set_requires_grad(self.ln_final, False)
    
    def forward(self, text):
        """
        Encode text using CLIP
        
        Args:
            text: List of text strings
        
        Returns:
            cond: Text embeddings [batch_size, 1, 768]
        """
        device = next(self.clip_transformer.parameters()).device
        
        with torch.no_grad():
            text_tokens = clip.tokenize(text, truncate=True).to(device)
            x = self.token_embedding(text_tokens).type(self._dtype)
            pe_tokens = x + self.positional_embedding.type(self._dtype)
            x = pe_tokens.permute(1, 0, 2)  # NLD -> LND
            x = self.clip_transformer(x)
            x = x.permute(1, 0, 2)
            clip_out = self.ln_final(x).type(self._dtype)
        
        out = self.clipTransEncoder(clip_out)
        out = self.clip_ln(out)
        
        cond = out[torch.arange(x.shape[0]), text_tokens.argmax(dim=-1)]
        return cond.unsqueeze(1)


class VAEHelper:
    """Helper class for VAE operations with single/dual person support"""
    
    def __init__(self, vae, feats2joints, latent_dim, is_dual_person=True):
        """
        Args:
            vae: VAE model
            feats2joints: Function to convert features to joints
            latent_dim: Latent dimension size
            is_dual_person: Whether to handle dual person data
        """
        self.vae = vae
        self.feats2joints = feats2joints
        self.latent_dim = latent_dim
        self.is_dual_person = is_dual_person
        self.feature_dim = 262  # Single person feature dimension
    
    def encode_motion(self, feats_ref, lengths):
        """
        Encode motion features to latent space
        
        Args:
            feats_ref: Motion features [bs, seq_len, feat_dim]
            lengths: Sequence lengths
        
        Returns:
            z: Latent codes
            For dual person: [bs, n_tokens, 2*latent_dim]
            For single person: [bs, n_tokens, latent_dim]
        """
        assert feats_ref.dim() == 3, "Input features should be 3D tensor [bs, seq_len, feat_dim]"
        assert feats_ref.shape[-1] == self.feature_dim * 2, 'Input feature dimension mismatch.'
        if self.is_dual_person:
            z, _ = self.vae.encode(feats_ref, lengths)
        else:
            # Split into ego and non-ego motion
            z_ego, _ = self.vae.encode(feats_ref[..., :self.feature_dim], lengths)
            z_glo, _ = self.vae.encode(feats_ref[..., self.feature_dim:], lengths)
            z = torch.cat([z_ego, z_glo], dim=-1)
        
        return z
    
    def decode_motion(self, z, lengths):
        """
        Decode latent codes to motion features
        
        Args:
            z: Latent codes
            lengths: Sequence lengths
        
        Returns:
            feats_rst: Reconstructed motion features
        """
        assert z.dim() == 3, "Latent codes should be 3D tensor [bs, n_tokens, latent_dim]"
        assert z.shape[1:] == (self.latent_dim[0],  self.latent_dim[-1] if self.is_dual_person else self.latent_dim[-1] * 2), "Latent codes shape mismatch."
        if self.is_dual_person:
            feats_rst = self.vae.decode(z, lengths)
        else:
            # Split and decode separately
            z1, z2 = z[..., :self.latent_dim[0], :self.latent_dim[-1]], z[..., :self.latent_dim[0], self.latent_dim[-1]:]
            feats_rst1 = self.vae.decode(z1, lengths)
            feats_rst2 = self.vae.decode(z2, lengths)
            feats_rst = torch.cat([feats_rst1, feats_rst2], dim=-1)
        
        return feats_rst
    
    def latents_to_skeleton(self, latents, lengths):
        """
        Convert latent codes to skeleton joints
        
        Args:
            latents: Latent codes
            lengths: Sequence lengths
        
        Returns:
            skeleton: Joint positions
        """
        motion = self.decode_motion(latents, lengths)
        skeleton = self.feats2joints(motion)
        return skeleton
    


class DataPreprocessor:
    """数据预处理辅助类,处理InterHuman数据的归一化和特征分割"""
    
    def __init__(self, normalizer=None, is_dual_person=True):
        self.normalizer = normalizer
        self.is_dual_person = is_dual_person
        self.single_feat_dim = 262
    
    def normalize(self, feats):
        """归一化特征 [bs, seq, 524] -> [bs, seq, 524]"""
        if self.normalizer is None:
            return feats
        return self.normalizer.forward(
            feats.reshape(-1, 300, 2, 262)
        ).reshape(-1, 300, 524)
    
    def denormalize(self, feats):
        """反归一化特征"""
        if self.normalizer is None:
            return feats
        return self.normalizer.backward(
            feats.reshape(-1, 300, 2, 262)
        ).reshape(-1, 300, 524)
    
    def random_select_person(self, feats):
        """随机选择一个人的特征用于单人训练"""
        import numpy as np
        if np.random.rand() < 0.5:
            return feats[..., :self.single_feat_dim]
        return feats[..., self.single_feat_dim:]
    
    def apply_mask(self, data, lengths, device):
        """应用序列掩码"""
        from mld.data.utils import lengths_to_mask
        masks = lengths_to_mask(torch.tensor(lengths).to(device), device=device)
        return data * masks.unsqueeze(-1), masks


class JointReshaper:
    """关节数据reshape辅助类"""
    
    @staticmethod
    def reshape_by_feat_dim(joints, feat_dim):
        """根据特征维度reshape关节数据"""
        bs = joints.shape[0]
        if feat_dim == 524:
            return joints.reshape(bs, -1, 44, 3)
        elif feat_dim == 262:
            return joints.reshape(bs, -1, 22, 3)
        else:
            raise ValueError(f"Unsupported feature dimension: {feat_dim}")
    
    @staticmethod
    def apply_mask_to_joints(joints, masks):
        """对关节数据应用掩码"""
        bs, seq_len = joints.shape[:2]
        num_joints = joints.shape[2]
        flat_joints = joints.reshape(bs, seq_len, -1)
        masked = flat_joints * masks.unsqueeze(-1)
        return masked.reshape(bs, seq_len, num_joints, 3)


class EvalPreprocessor:
    """评估预处理辅助类"""
    
    def __init__(self, normalizer, evaluator):
        self.normalizer = normalizer
        self.evaluator = evaluator
    
    def prepare_batch(self, batch, mm_num_repeats=None):
        """准备评估批次数据,处理multi-modal重复"""
        texts = batch["text"]
        motions = batch["motion"].detach().clone()
        lengths = [i + 1 for i in batch["length"]]
        
        # 归一化
        if self.normalizer:
            motions = self.normalizer.forward(
                motions.reshape(-1, 300, 2, 262).clone()
            ).reshape(-1, 300, 524)
        
        # Multi-modal重复
        if mm_num_repeats and mm_num_repeats > 1:
            texts = texts * mm_num_repeats
            motions = motions.repeat_interleave(mm_num_repeats, dim=0)
            lengths = lengths * mm_num_repeats
        
        return texts, motions, lengths
    
    def get_embeddings(self, motions, texts, lengths, is_mm=False):
        """获取评估用的embeddings"""
        if not self.evaluator:
            return None, None, None
        
        text_emb, motion_emb = self.evaluator.get_co_embeddings_524(
            motions, texts, lengths
        )
        return text_emb, motion_emb


class CFGHelper:
    """Classifier-Free Guidance辅助类"""
    
    def __init__(self, guidance_scale=7.5, uncond_prob=0.1):
        self.guidance_scale = guidance_scale
        self.uncond_prob = uncond_prob
        self.do_cfg = guidance_scale > 1.0
    
    def prepare_text_for_training(self, texts):
        """训练时准备文本(应用CFG概率)"""
        return apply_classifier_free_guidance(
            texts, 
            uncond_prob=self.uncond_prob,
            uncond_token=""
        )
    
    def prepare_text_for_inference(self, texts, condition='text'):
        """推理时准备文本(扩展为条件+无条件)"""
        if not self.do_cfg:
            return texts
        
        uncond_tokens = [""] * len(texts)
        if condition == 'text':
            return uncond_tokens + texts
        elif condition == 'text_uncond':
            return uncond_tokens + uncond_tokens
        return texts


def apply_classifier_free_guidance(text_list, uncond_prob=0.1, uncond_token=""):
    """
    Apply classifier-free guidance by randomly replacing text with unconditional token
    
    Args:
        text_list: List of text strings
        uncond_prob: Probability of using unconditional token
        uncond_token: Token to use for unconditional generation
    
    Returns:
        text_list: Modified text list with some items replaced
    """
    import numpy as np
    return [uncond_token if np.random.rand() < uncond_prob else text for text in text_list]


import torch
from mld.data.utils import MotionNormalizerTorch, lengths_to_mask


class MotionNormalizationHelper:
    """
    Helper for InterHuman motion normalization/denormalization
    Handles the reshape → normalize/denormalize → reshape pattern
    """
    
    def __init__(self, normalizer: MotionNormalizerTorch, single_person_feat_dim: int = 262):
        self.normalizer = normalizer
        self.feat_dim = single_person_feat_dim
    
    def normalize(self, motion: torch.Tensor) -> torch.Tensor:
        """
        Normalize dual-person motion
        
        Args:
            motion: [B, T, 2*feat_dim]
        Returns:
            normalized: [B, T, 2*feat_dim]
        """
        return self.normalizer.forward(
            motion.reshape(-1, 300, 2, self.feat_dim).clone()
        ).reshape(-1, 300, 2 * self.feat_dim)
    
    def denormalize(self, motion: torch.Tensor) -> torch.Tensor:
        """
        Denormalize dual-person motion
        
        Args:
            motion: [B, T, 2*feat_dim]
        Returns:
            denormalized: [B, T, 2*feat_dim]
        """
        return self.normalizer.backward(
            motion.reshape(-1, 300, 2, self.feat_dim).clone().detach()
        ).reshape(-1, 300, 2 * self.feat_dim)


class InterHumanEvaluationHelper:
    """
    Helper for InterHuman evaluation embeddings and post-processing
    Encapsulates the complete evaluation pipeline
    """
    
    def __init__(self, evaluator_wrapper):
        self.evaluator = evaluator_wrapper
    
    @staticmethod
    def _apply_gaussian_filter(
        feats: torch.Tensor,
        sigma: float,
        truncate: float = 4.0
    ) -> torch.Tensor:
        """
        Apply 1-D Gaussian filter along the time axis (axis=1) of feats.
        Supports both [B, T, D] and [B, T, J, 3] (or any [B, T, ...]) shapes.
        Internally flattens all dims after T, filters, then restores original shape.

        Args:
            feats:   [B, T, ...] tensor (e.g. [B,T,D] or [B,T,J,3])
            sigma:   Standard deviation of the Gaussian kernel along time
            truncate: Truncate the filter at this many standard deviations

        Returns:
            filtered: same shape as input (same device/dtype as input)
        """
        device = feats.device
        dtype  = feats.dtype
        orig_shape = feats.shape                              # e.g. [B, T, J, 3]
        B, T = orig_shape[0], orig_shape[1]
        arr = feats.detach().cpu().float().numpy().reshape(B, T, -1)  # [B, T, D_flat]
        arr = gaussian_filter1d(arr, sigma=sigma, axis=1, truncate=truncate)
        return torch.from_numpy(arr).reshape(orig_shape).to(dtype=dtype, device=device)
    
    def compute_embeddings(self, motions: torch.Tensor, texts: list, lengths: list):
        """
        Compute text and motion embeddings
        
        Args:
            motions: Motion features [B, T, feat_dim]
            texts: List of text descriptions
            lengths: List of motion lengths
        
        Returns:
            text_emb: Text embeddings
            motion_emb: Motion embeddings
        """
        return self.evaluator.get_co_embeddings_524(motions, texts, lengths)
    
    def compute_motion_embedding(self, motions: torch.Tensor, texts: list, lengths: list):
        """
        Compute motion-only embeddings
        
        Args:
            motions: Motion features [B, T, feat_dim]
            texts: List of text descriptions
            lengths: List of motion lengths
        
        Returns:
            motion_emb: Motion embeddings
        """
        return self.evaluator.get_motion_embeddings_524(motions, texts, lengths)
    
    def postprocess_eval_results(
        self, 
        motions: torch.Tensor,
        feats_rst: torch.Tensor,
        joints_ref: torch.Tensor,
        joints_rst: torch.Tensor,
        texts: list,
        batch_texts: list,
        lengths: list,
        batch_lengths: list,
        is_mm: bool = False,
        mm_num_repeats: int = 1
    ) -> dict:
        """
        Complete post-processing for InterHuman evaluation
        Applies masks and computes embeddings
        
        Args:
            motions: Reference motions [B, T, feat_dim]
            feats_rst: Reconstructed motions [B, T, feat_dim]
            joints_ref: Reference joints [B, T, J, 3]
            joints_rst: Reconstructed joints [B, T, J, 3]
            texts: Text descriptions (potentially repeated for MM)
            batch_texts: Original batch text descriptions
            lengths: Sequence lengths (potentially repeated for MM)
            batch_lengths: Original batch lengths
            is_mm: Whether multi-modal evaluation
            mm_num_repeats: Number of repeats for MM evaluation
        
        Returns:
            Result dictionary with masked data and embeddings
        """
        # Apply mask
        masks_ih = lengths_to_mask(torch.tensor(lengths), device=feats_rst.device)
        motions = motions * masks_ih.unsqueeze(-1)
        feats_rst = feats_rst * masks_ih.unsqueeze(-1)
        
        # Reshape and mask joints (44 joints for dual-person)
        joints_ref = (joints_ref.reshape(feats_rst.shape[0], -1, 3 * 44) * 
                     masks_ih.unsqueeze(-1)).reshape(feats_rst.shape[0], -1, 44, 3)
        joints_rst = (joints_rst.reshape(feats_rst.shape[0], -1, 3 * 44) * 
                     masks_ih.unsqueeze(-1)).reshape(feats_rst.shape[0], -1, 44, 3)
        
        # Compute embeddings
        text_emb, motion_emb = self.compute_embeddings(
            motions, batch_texts, batch_lengths
        )
        recons_emb = self.compute_motion_embedding(
            feats_rst, batch_texts, batch_lengths
        )
        
        # Handle multi-modal case
        if is_mm:
            text_emb, motion_emb = self.compute_embeddings(
                motions, texts, batch_lengths * mm_num_repeats
            )
            recons_emb = self.compute_motion_embedding(
                feats_rst, texts, batch_lengths * mm_num_repeats
            )
        
        return {
            "m_ref": motions,
            "m_rst": feats_rst,
            "lat_t": text_emb,
            "lat_m": motion_emb,
            "lat_rm": recons_emb,
            "joints_ref": joints_ref,
            "joints_rst": joints_rst,
        }



def filter_timestep(skele, timesteps, timesteps_threshold):
    """Filter skeletons based on timesteps for loss computation"""
    if any(timesteps > 1.1):
        timesteps = timesteps / 1000.0  # Convert to [0,1] range if needed
    mask = (timesteps < timesteps_threshold).unsqueeze(-1).unsqueeze(-1).unsqueeze(-1)
    return skele * mask
