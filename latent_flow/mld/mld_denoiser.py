import torch
import torch.nn as nn
from torch import  nn
from mld.models.operator import (SkipTransformerEncoder,
                                                 TransformerDecoder,
                                                 TransformerDecoderLayer,
                                                 TransformerEncoder,
                                                 TransformerEncoderLayer,
                                                 PositionalEncoding, EmbedAction,
                                                 TimestepEmbedding, Timesteps, build_position_encoding, zero_module
                                                 )
from mld.data.utils import lengths_to_mask
from typing import Optional, Union
import os

class MldDenoiser(nn.Module):
    # ========================================
    # CONFIGURABLE PARAMETERS (High Priority)
    # ========================================
    
    JOINT_PERSON = os.getenv('JOINT_PERSON') == "True"  # Joint person mode from environment
    

    # NUM_LAYERS = 11               # Number of transformer layers
    # ADAPTER = 'True'              # Whether to use pre/post projection layers



    # HIDDEN_DIM = 512             # Hidden dimension for projections
    # ARCH = "trans_enc"           # Architecture type
    # ACTIVATION = "gelu"          # Activation function
    # PE_TYPE = "mld"              # Position encoding type: "mld" or "actor"

    
    # Lower priority parameters (can be overridden by config)
    # FF_SIZE = 1024
    # NUM_HEADS = 4
    # DROPOUT = 0.1
    # NORMALIZE_BEFORE = False
    # TEXT_ENCODED_DIM = 768
    # FLIP_SIN_TO_COS = True
    # FREQ_SHIFT = 0
    # POSITION_EMBEDDING = "learned"
    # ABLATION_SKIP_CONNECTION = True
    
    # ========================================

    def __init__(self,
                 ablation,
                 condition,
                 latent_dim: list,
                 ff_size: int,
                 num_layers: int,
                 num_heads: int,
                 dropout,
                 normalize_before,
                 activation,
                 flip_sin_to_cos: bool,
                 position_embedding: str,
                 arch: str,
                 freq_shift: int,
                 text_encoded_dim: int,
                 hidden_dim: int,
                 adapter: str,
                 frame_count_cond: bool = False,
                 frame_count_film: bool = False,
                 ) -> None:

        super().__init__()
        assert adapter in ['True', 'False'], "ADAPTER must be 'True' or 'False'"
        
        # Adjust latent_dim based on JOINT_PERSON mode
        joint_person = getattr(self, "JOINT_PERSON", self.JOINT_PERSON)
        if joint_person:
            latent_dim = [latent_dim[0], latent_dim[1]]
        else:
            latent_dim = [latent_dim[0], latent_dim[1] * 2]
        
        # Ablation parameters
        pe_type = ablation.get("PE_TYPE")
        ablation_skip_connection = ablation.get("SKIP_CONNECT")
        
        # ========================================
        # Model Construction
        # ========================================
        
        add_pre_post_proj = adapter == 'True'
        self.latent_dim =  hidden_dim if add_pre_post_proj else latent_dim[-1]
        

        self.latent_pre = nn.Linear(latent_dim[-1], self.latent_dim) if add_pre_post_proj else nn.Identity()
        self.latent_post = nn.Linear(self.latent_dim, latent_dim[-1]) if add_pre_post_proj else nn.Identity()
        
        self.text_encoded_dim = text_encoded_dim
        self.condition = condition
        self.abl_plus = False
        self.ablation_skip_connection = ablation_skip_connection
        self.arch = arch
        self.pe_type = pe_type


        # Time and text embedding projections
        if self.condition in ["text", "text_uncond"]:
            self.time_proj = Timesteps(text_encoded_dim, flip_sin_to_cos, freq_shift)
            self.time_embedding = TimestepEmbedding(text_encoded_dim, self.latent_dim)
            # 2026-11-17 (user, option C): frame count (L+1) -> sinusoid -> MLP, ADDED to all latent tokens after latent_pre; last layer zero-init
            self.frame_count_cond = bool(frame_count_cond)
            if self.frame_count_cond:
                self.frame_count_proj = Timesteps(text_encoded_dim, flip_sin_to_cos, freq_shift)
                self.frame_count_embedding = TimestepEmbedding(text_encoded_dim, self.latent_dim)
                nn.init.zeros_(self.frame_count_embedding.linear_2.weight); nn.init.zeros_(self.frame_count_embedding.linear_2.bias)
            # 2026-11-18 (user + Astra #3): per-layer FiLM by frame count: own sinusoid->MLP (normal init) -> zero-init linear -> (gamma, beta) per
            # encoder layer, x <- x * (1 + gamma) + beta on all tokens after every layer; zero-init => identical to the plain model at start
            self.frame_count_film = bool(frame_count_film)
            if self.frame_count_film:
                assert self.frame_count_cond, 'frame_count_film builds on frame_count_cond'
                self.film_proj = Timesteps(text_encoded_dim, flip_sin_to_cos, freq_shift)
                self.film_mlp = TimestepEmbedding(text_encoded_dim, self.latent_dim)
                self.film_out = nn.Linear(self.latent_dim, 2 * self.latent_dim * num_layers)
                nn.init.zeros_(self.film_out.weight); nn.init.zeros_(self.film_out.bias); self.film_layers = num_layers
            
            if text_encoded_dim != self.latent_dim:
                self.emb_proj = nn.Sequential(
                    nn.ReLU(), nn.Linear(text_encoded_dim, self.latent_dim))

        # Position encoding
        if self.pe_type == "actor":
            self.query_pos = PositionalEncoding(self.latent_dim, dropout)
            self.mem_pos = PositionalEncoding(self.latent_dim, dropout)
        elif self.pe_type == "mld":
            self.query_pos = build_position_encoding(
                self.latent_dim, position_embedding=position_embedding)
            self.mem_pos = build_position_encoding(
                self.latent_dim, position_embedding=position_embedding)
        else:
            raise ValueError(f"Not Support PE type: {self.pe_type}")

        # Transformer encoder
        if self.arch == "trans_enc":
            if self.ablation_skip_connection:
                encoder_layer = TransformerEncoderLayer(
                    self.latent_dim,
                    num_heads,
                    ff_size,
                    dropout,
                    activation,
                    normalize_before,
                )
            encoder_norm = nn.LayerNorm(self.latent_dim)
            self.encoder = SkipTransformerEncoder(encoder_layer, num_layers, encoder_norm,
                                                    return_intermediate=False)
        else:
            raise ValueError(f"Not supported architecture: {self.arch}!")



    def forward(self,
                sample,
                timestep,
                encoder_hidden_states,
                lengths=None,
                timestep_cond: Optional[torch.Tensor] = None,
                controlnet_cond: Optional[torch.Tensor] = None,
                controlnet_residuals: Optional[list[torch.Tensor]] = None):
        # 0.  dimension matching
        # sample [latent_dim[0], batch_size, latent_dim] <= [batch_size, latent_dim[0], latent_dim[1]]
        sample = sample.permute(1, 0, 2) # [bn, 1, 256]
        sample = self.latent_pre(sample)
        if getattr(self, 'frame_count_cond', False):
            if lengths in [None, []]: raise ValueError("frame_count_cond requires lengths (L+1)")
            _fc = torch.as_tensor(lengths, device=sample.device).reshape(-1).float()
            if _fc.numel() != sample.shape[1]: raise ValueError(f"frame count batch {_fc.numel()} != {sample.shape[1]}")
            _keep = (_fc > 0).to(sample.dtype).reshape(1, -1, 1)  # 2026-11-18: frame count 0 = null length (length-CFG dropout / unconditional branch)
            sample = sample + _keep * self.frame_count_embedding(self.frame_count_proj(_fc).to(dtype=sample.dtype)).unsqueeze(0)
            if getattr(self, 'frame_count_film', False):
                _g = self.film_out(self.film_mlp(self.film_proj(_fc).to(dtype=sample.dtype))) * _keep[0]  # [bs, 2*d*n_layers]
                _film = [(a.unsqueeze(0), b.unsqueeze(0)) for a, b in (c.chunk(2, -1) for c in _g.chunk(self.film_layers, -1))]
            else:
                _film = None
        else:
            _film = None


        # 0. check lengths for no vae (diffusion only)
        if lengths not in [None, []]:
            mask = lengths_to_mask(lengths, sample.device)


        # 1. time_embedding
        # broadcast to batch dimension in a way that's compatible with ONNX/Core ML
        timesteps = timestep.expand(sample.shape[1]).clone()
        time_emb = self.time_proj(timesteps)
        time_emb = time_emb.to(dtype=sample.dtype)
        # [1, bs, latent_dim] <= [bs, latent_dim]
        time_emb = self.time_embedding(time_emb).unsqueeze(0)

        # 2. condition + time embedding

        # text_emb [seq_len, batch_size, text_encoded_dim] <= [batch_size, seq_len, text_encoded_dim]
        encoder_hidden_states = encoder_hidden_states.permute(1, 0, 2)
        text_emb = encoder_hidden_states  # [num_words, bs, latent_dim]
        # textembedding projection
        if self.text_encoded_dim != self.latent_dim:
            # [1 or 2, bs, latent_dim] <= [1 or 2, bs, text_encoded_dim]
            text_emb_latent = self.emb_proj(text_emb)
        else:
            text_emb_latent = text_emb

        emb_latent = torch.cat((time_emb, text_emb_latent), 0)



        # 4. transformer
        if self.arch == "trans_enc":
            xseq = torch.cat((sample, emb_latent), axis=0)

            xseq = self.query_pos(xseq)

            tokens = self.encoder(xseq, controlnet_residuals=controlnet_residuals, film=_film)

            sample = tokens[:sample.shape[0]]
        else:
            raise NameError


        # 5. [batch_size, latent_dim[0], latent_dim[1]] <= [latent_dim[0], batch_size, latent_dim[1]]
        sample = sample.permute(1, 0, 2)
        sample = self.latent_post(sample)
        return (sample, )


