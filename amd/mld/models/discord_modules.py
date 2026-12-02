"""DisCoRD Modules - Discrete Token's Continuous Rectified Flow Decoding

Contains two conditional projection strategies:
- SimpleRepeatProjector: Simple repeat upsampling
- RepeatStackProjector: Stack-Project-Unstack complete implementation
"""
import torch
import torch.nn as nn
from typing import Tuple
import math
from mld.models.operator import (
    SkipTransformerDecoder,
    TransformerDecoder,
    TransformerDecoderLayer,
    build_position_encoding
)

class SimpleRepeatProjector(nn.Module):
    def __init__(self, latent_dim: Tuple[int, int], target_frames: int, hidden_dim: int = 768):
        super().__init__()
        self.latent_dim = latent_dim
        self.target_frames = target_frames
        self.hidden_dim = hidden_dim

        self.proj = nn.Sequential(
            nn.Linear(latent_dim[-1]*2, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, hidden_dim)
        )
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        # bs, n_tokens, feat_dim = z.shape
        # repeat_factor = self.target_frames // n_tokens
        
        # # Repeat
        # z_repeated = z.repeat_interleave(repeat_factor, dim=1)
        
        # # Handle remainder: use LAST tokens instead of FIRST (avoid gradient overlap)
        # if z_repeated.shape[1] < self.target_frames:
        #     remainder = self.target_frames - z_repeated.shape[1]
        #     # Use LAST tokens, not first!
        #     #padding = z[:, -remainder:, :]  # ← Key fix!
        #     padding = torch.zeros(bs, remainder, feat_dim, device=z.device, dtype=z.dtype)
        #     z_repeated = torch.cat([z_repeated, padding], dim=1)
        # elif z_repeated.shape[1] > self.target_frames:
        #     z_repeated = z_repeated[:, :self.target_frames, :]
        z_repeated = z
        out = self.proj(z_repeated)
        # 缩放以补偿 repeat 带来的梯度放大
        #out = out / math.sqrt(repeat_factor)
        return out




class RepeatStackProjector(nn.Module):
    """DisCoRD Complete Projector (Approach B)

    Implements Repeat-Stack-Project-Unstack mechanism.
    Allows network to learn frame-specific features through stacking.

    Args:
        latent_dim: [n_tokens, feat_dim] latent space dimensions
        target_frames: Target number of frames
        hidden_dim: Output feature dimension
        q_factor: Upsampling factor (how many frames per token)
    """
    def __init__(self, latent_dim: Tuple[int, int], target_frames: int, hidden_dim: int = 512, q_factor: int = 4):
        super().__init__()
        self.latent_dim = latent_dim
        self.target_frames = target_frames
        self.hidden_dim = hidden_dim
        self.q_factor = q_factor

        in_dim = latent_dim[-1]

        # Stack processing: learn temporal patterns
        # Input is [bs, in_dim * q_factor, n_tokens]
        self.stack_process = nn.Conv1d(
            in_dim * q_factor,
            in_dim * q_factor,
            kernel_size=3,
            padding=1,
            groups=q_factor  # Group convolution, each group learns different frame features
        )

        # Output projection
        self.out_proj = nn.Sequential(
            nn.Conv1d(in_dim, hidden_dim, kernel_size=1),
            nn.GELU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=1)
        )

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass

        Args:
            z: [batch, n_tokens, feat_dim] latent representation

        Returns:
            [batch, target_frames, hidden_dim] frame-level conditional features
        """
        bs, n_tokens, feat_dim = z.shape

        # Convert to [bs, feat_dim, n_tokens] for convolution
        z = z.permute(0, 2, 1)

        # 1. Repeat: simple copy to restore temporal resolution
        # [bs, feat_dim, n_tokens] -> [bs, feat_dim, n_tokens * q_factor]
        x = z.repeat_interleave(self.q_factor, dim=-1)

        # 2. Stack: stack temporal neighbors into channel dimension
        # [bs, feat_dim, n_tokens * q_factor] -> [bs, feat_dim * q_factor, n_tokens]
        T = x.shape[-1]
        x = x.reshape(bs, feat_dim * self.q_factor, T // self.q_factor)

        # 3. Project: learn frame-specific transformations
        x = self.stack_process(x)

        # 4. Unstack: restore shape
        # [bs, feat_dim * q_factor, n_tokens] -> [bs, feat_dim, n_tokens * q_factor]
        x = x.reshape(bs, feat_dim, T)

        # 5. Output projection
        x = self.out_proj(x)

        # Convert back to [bs, target_frames, hidden_dim]
        x = x.permute(0, 2, 1)

        # Handle length matching with interpolation for smooth upsampling
        if x.shape[1] != self.target_frames:
            # Use interpolation to match target frames
            # x: [bs, current_frames, hidden_dim] -> [bs, hidden_dim, current_frames]
            x = x.permute(0, 2, 1)
            x = torch.nn.functional.interpolate(x, size=self.target_frames, mode='linear', align_corners=False)
            x = x.permute(0, 2, 1)  # Back to [bs, target_frames, hidden_dim]

        return x


class TransDecProjector(nn.Module):
    """Transformer Decoder based Projector
    
    Uses Transformer Decoder architecture to upsample from compressed tokens to target frames.
    Query embeddings represent target frame positions, and cross-attention extracts information
    from the compressed memory.
    
    Args:
        latent_dim: [n_tokens, feat_dim] input latent dimensions
        target_frames: Target number of output frames
        hidden_dim: Hidden dimension for transformer
        num_layers: Number of decoder layers (default: 2)
        num_heads: Number of attention heads (default: 4)
        dropout: Dropout rate (default: 0.1)
        activation: Activation function (default: "gelu")
        normalize_before: Apply layer norm before attention (default: False)
    """
    def __init__(
        self, 
        latent_dim: Tuple[int, int], 
        target_frames: int, 
        hidden_dim: int = 512,
        num_layers: int = 2,
        num_heads: int = 4,
        dropout: float = 0.1,
        activation: str = "gelu",
        normalize_before: bool = False
    ):
        super().__init__()
        self.latent_dim = latent_dim
        self.target_frames = target_frames
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # 1. Input projection: feat_dim -> hidden_dim
        self.input_proj = nn.Linear(latent_dim[-1] * 2, hidden_dim)
        
        # 2. Learnable query embeddings for target frames
        self.query_embed = nn.Embedding(target_frames, hidden_dim)
        
        # 3. Position encodings (learned)
        self.query_pos = build_position_encoding(
            hidden_dim, 
            position_embedding="learned",
            max_len=target_frames
        )
        self.memory_pos = build_position_encoding(
            hidden_dim,
            position_embedding="learned", 
            max_len=1024
        )
        
        # 4. Transformer Decoder
        ff_size = hidden_dim * 4
        decoder_layer = TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=num_heads,
            dim_feedforward=ff_size,
            dropout=dropout,
            activation=activation,
            normalize_before=normalize_before,
            norm_eps=1e-5
        )
        decoder_norm = nn.LayerNorm(hidden_dim, eps=1e-5)
        self.decoder = TransformerDecoder(
            decoder_layer, 
            num_layers, 
            decoder_norm
        )
        
    def forward(self, z: torch.Tensor) -> torch.Tensor:
        """Forward pass
        
        Args:
            z: [batch, n_tokens, feat_dim] compressed latent representation
            
        Returns:
            [batch, target_frames, hidden_dim] upsampled frame-level features
        """
        bs, n_tokens, feat_dim = z.shape
        
        # Project input to hidden dimension
        memory = self.input_proj(z)  # [bs, n_tokens, hidden_dim]
        memory = memory.permute(1, 0, 2)  # [n_tokens, bs, hidden_dim]
        
        # Create query embeddings for target frames
        # [target_frames, bs, hidden_dim]
        query = self.query_embed.weight.unsqueeze(1).repeat(1, bs, 1)
        
        # Apply position encodings
        query = self.query_pos(query)
        memory = self.memory_pos(memory)
        
        # Decoder forward with self-attention and cross-attention
        output = self.decoder(tgt=query, memory=memory)
        
        # TransformerDecoder returns [1, seq_len, bs, hidden_dim] when return_intermediate=False
        # or [num_layers, seq_len, bs, hidden_dim] when return_intermediate=True
        if output.dim() == 4:
            output = output[-1]  # Take last layer: [seq_len, bs, hidden_dim]
        
        # Convert back to [bs, target_frames, hidden_dim]
        return output.permute(1, 0, 2)


class ConditionProjectorFactory:
    """Conditional Projector Factory

    Automatically selects appropriate projector based on configuration.
    """
    @staticmethod
    def create(projector_type: str, latent_dim: Tuple[int, int], target_frames: int, hidden_dim: int = 512, q_factor: int = 4, num_layers: int = 2, num_heads: int = 4):
        """Create projector

        Args:
            projector_type: 'simple_repeat', 'repeat_stack', or 'trans_dec'
            latent_dim: [n_tokens, feat_dim]
            target_frames: Target number of frames
            hidden_dim: Output dimension
            q_factor: Upsampling factor (only for repeat_stack)
            num_layers: Number of transformer layers (only for trans_dec)
            num_heads: Number of attention heads (only for trans_dec)

        Returns:
            Projector instance
        """
        if projector_type == 'simple_repeat':
            return SimpleRepeatProjector(latent_dim, target_frames, hidden_dim)
        elif projector_type == 'repeat_stack':
            return RepeatStackProjector(latent_dim, target_frames, hidden_dim, q_factor)
        elif projector_type == 'trans_dec':
            return TransDecProjector(latent_dim, target_frames, hidden_dim, num_layers, num_heads)
        else:
            raise ValueError(f"Unknown projector type: {projector_type}. Choose 'simple_repeat', 'repeat_stack', or 'trans_dec'.")


if __name__ == "__main__":
    # Unit tests
    print("Testing DisCoRD Projectors...")

    batch_size = 4
    n_tokens = 16
    feat_dim = 32
    target_frames = 196
    hidden_dim = 512

    # Note: SimpleRepeatProjector expects feat_dim*2 as input (for two-person interaction)
    z = torch.randn(batch_size, n_tokens, feat_dim * 2)

    # Test Approach A: SimpleRepeatProjector (no upsampling, just projection)
    print("\nTesting SimpleRepeatProjector (Approach A - Simple Projection)...")
    projector_a = SimpleRepeatProjector([n_tokens, feat_dim], target_frames, hidden_dim)
    out_a = projector_a(z)
    print(f"Input shape: {z.shape}")
    print(f"Output shape: {out_a.shape}")
    # Note: SimpleRepeatProjector doesn't upsample, so output frames = input frames
    assert out_a.shape == (batch_size, n_tokens, hidden_dim), "Shape mismatch!"
    print("✓ Approach A test passed")

    # Test Approach B: RepeatStackProjector (with upsampling)
    print("\nTesting RepeatStackProjector (Approach B - Repeat-Stack)...")
    projector_b = RepeatStackProjector([n_tokens, feat_dim * 2], target_frames, hidden_dim, q_factor=4)
    out_b = projector_b(z)
    print(f"Input shape: {z.shape}")
    print(f"Output shape: {out_b.shape}")
    assert out_b.shape == (batch_size, target_frames, hidden_dim), "Shape mismatch!"
    print("✓ Approach B test passed")

    # Test Approach C: TransDecProjector (Transformer Decoder with upsampling)
    print("\nTesting TransDecProjector (Approach C - Transformer Decoder)...")
    projector_c = TransDecProjector([n_tokens, feat_dim], target_frames, hidden_dim, num_layers=2, num_heads=4)
    out_c = projector_c(z)
    print(f"Input shape: {z.shape}")
    print(f"Output shape: {out_c.shape}")
    assert out_c.shape == (batch_size, target_frames, hidden_dim), "Shape mismatch!"
    print("✓ Approach C test passed")

    print("\nAll tests passed! ✓")
