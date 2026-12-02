import torch
import torch.nn as nn
from torch import  nn
from mld.models.operator import (SkipTransformerEncoder,
                                                 SkipTransformerDecoder,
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
                 dual_head_sigma: float = 0.0,
                 frame_inject_tokens: int = 0,
                 frame_count_cond: bool = False,
                 frame_count_mode: str = 'time',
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
        
        # Legacy mode: hidden_dim==512 matches old FlowSampler latent checkpoints
        # (input_dim=64, latent_post, max_len=500, no MeanFlow heads)
        self._legacy_mode = (hidden_dim == 512)
        input_dim = 64 if self._legacy_mode else 524
        max_len = 500 if self._legacy_mode else 1024

        add_pre_post_proj = adapter == 'True'
        self.latent_dim =  hidden_dim if add_pre_post_proj else latent_dim[-1]

        self.latent_pre = nn.Linear(input_dim, self.latent_dim) if add_pre_post_proj else nn.Identity()
        if self._legacy_mode:
            self.latent_post = nn.Linear(self.latent_dim, input_dim) if add_pre_post_proj else nn.Identity()
        else:
            self.u_head = nn.Linear(self.latent_dim, input_dim) if add_pre_post_proj else nn.Identity()
            self.v_head = nn.Linear(self.latent_dim, input_dim) if add_pre_post_proj else nn.Identity()
        # 2026-11-14 (user, structural ablations; both default off and output-preserving at initialisation):
        # dual_head_sigma > 0: second output head; u = G(u_low_head) + (u_high_head - G(u_high_head)), G = fixed
        #   valid-frame temporal Gaussian (sigma in frames), i.e. complementary band projections P_L = G, P_H = I - G.
        #   u_head_hi is a copy of u_head, so the initial output equals the single-head output exactly.
        # frame_inject_tokens > 0: the last N memory tokens (frame-aligned z projector output) are ALSO added to the
        #   motion queries frame-by-frame through a zero-initialised linear map; cross-attention is unchanged.
        self.dual_head_sigma = float(dual_head_sigma)
        if self.dual_head_sigma:
            self.u_head_hi = nn.Linear(self.latent_dim, input_dim)
            self.u_head_hi.load_state_dict(self.u_head.state_dict())
        self.frame_inject_tokens = int(frame_inject_tokens)
        if self.frame_inject_tokens:
            self.frame_inject = nn.Linear(text_encoded_dim, self.latent_dim)
            nn.init.zeros_(self.frame_inject.weight); nn.init.zeros_(self.frame_inject.bias)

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
            # 2026-11-17 (user: latent flow must know the requested frame count; minimal change): sinusoidal frame count -> MLP,
            # ADDED to the timestep embedding; last layer zero-initialised so a resumed length-agnostic checkpoint is reproduced exactly.
            self.frame_count_cond = bool(frame_count_cond)
            self.frame_count_mode = frame_count_mode  # 'time' (added to the timestep token) | 'tokens' (added to all latent tokens after latent_pre; option C)
            assert frame_count_mode in ('time', 'tokens')
            if self.frame_count_cond:
                self.frame_count_proj = Timesteps(text_encoded_dim, flip_sin_to_cos, freq_shift)
                self.frame_count_embedding = TimestepEmbedding(text_encoded_dim, self.latent_dim)
                nn.init.zeros_(self.frame_count_embedding.linear_2.weight); nn.init.zeros_(self.frame_count_embedding.linear_2.bias)
            # 2026-11-18 (eval port of LATFEB2 SF arm): per-layer FiLM by frame count, x <- x * (1 + gamma) + beta after every encoder layer
            self.frame_count_film = bool(frame_count_film)
            if self.frame_count_film:
                assert self.frame_count_cond and frame_count_mode == 'tokens', 'frame_count_film builds on frame_count_cond (tokens mode)'
                self.film_proj = Timesteps(text_encoded_dim, flip_sin_to_cos, freq_shift)
                self.film_mlp = TimestepEmbedding(text_encoded_dim, self.latent_dim)
                self.film_out = nn.Linear(self.latent_dim, 2 * self.latent_dim * num_layers)
                nn.init.zeros_(self.film_out.weight); nn.init.zeros_(self.film_out.bias); self.film_layers = num_layers
            if not self._legacy_mode:
                self.ref_time_proj = Timesteps(text_encoded_dim, flip_sin_to_cos, freq_shift)
                self.ref_time_embedding = TimestepEmbedding(text_encoded_dim, self.latent_dim)

            if text_encoded_dim != self.latent_dim:
                self.emb_proj = nn.Sequential(
                    nn.ReLU(), nn.Linear(text_encoded_dim, self.latent_dim))

        # In-context scalar condition tokens used by improved MeanFlow (non-legacy only).
        if not self._legacy_mode:
            self.omega_proj = nn.Linear(1, self.latent_dim)

        # Position encoding
        if self.pe_type == "actor":
            self.query_pos = PositionalEncoding(self.latent_dim, dropout)
            self.mem_pos = PositionalEncoding(self.latent_dim, dropout)
        elif self.pe_type == "mld":
            self.query_pos = build_position_encoding(
                self.latent_dim, position_embedding=position_embedding, max_len=max_len)
            self.mem_pos = build_position_encoding(
                self.latent_dim, position_embedding=position_embedding, max_len=max_len)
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

        # Transformer decoder
        elif self.arch == "trans_dec":
            decoder_layer = TransformerDecoderLayer(
                self.latent_dim,
                num_heads,
                ff_size,
                dropout,
                activation,
                normalize_before,
                norm_eps=1e-5
            )
            decoder_norm = nn.LayerNorm(self.latent_dim, eps=1e-5)
            self.decoder = SkipTransformerDecoder(decoder_layer, num_layers, decoder_norm)

        else:
            raise ValueError(f"Not supported architecture: {self.arch}!")



    def forward(self,
                sample,
                timestep: Optional[torch.Tensor],
                encoder_hidden_states,
                t_start: Optional[torch.Tensor] = None,
                t_end: Optional[torch.Tensor] = None,
                omega: Optional[torch.Tensor] = None,
                return_velocity: bool = False,
                lengths=None,
                timestep_cond: Optional[torch.Tensor] = None,
                controlnet_cond: Optional[torch.Tensor] = None,
                controlnet_residuals: Optional[list[torch.Tensor]] = None):

        sample = sample.permute(1, 0, 2) # [bn, 1, 256]
        sample = self.latent_pre(sample)
        if getattr(self, 'frame_count_cond', False) and getattr(self, 'frame_count_mode', 'time') == 'tokens':
            if lengths in [None, []]: raise ValueError("frame_count_cond requires lengths (L+1)")
            _fc = torch.as_tensor(lengths, device=sample.device).reshape(-1).float()
            if _fc.numel() != sample.shape[1]: raise ValueError(f"frame count batch {_fc.numel()} != {sample.shape[1]}")
            _keep = (_fc > 0).to(sample.dtype).reshape(1, -1, 1)  # 2026-11-18 (eval port of LATFEB2): frame count 0 = null length
            sample = sample + _keep * self.frame_count_embedding(self.frame_count_proj(_fc).to(dtype=sample.dtype)).unsqueeze(0)
            if getattr(self, 'frame_count_film', False):
                _g = self.film_out(self.film_mlp(self.film_proj(_fc).to(dtype=sample.dtype))) * _keep[0]
                _film = [(a.unsqueeze(0), b.unsqueeze(0)) for a, b in (c.chunk(2, -1) for c in _g.chunk(self.film_layers, -1))]
            else:
                _film = None
        else:
            _film = None
        if self.frame_inject_tokens:
            fc = encoder_hidden_states[:, -self.frame_inject_tokens:]                # [B, N, text_dim]
            T_s = sample.shape[0]
            fc = fc[:, :T_s] if fc.shape[1] >= T_s else torch.cat([fc, fc[:, -1:].expand(-1, T_s - fc.shape[1], -1)], 1)
            sample = sample + self.frame_inject(fc).permute(1, 0, 2)



        # 0. check lengths for no vae (diffusion only)
        if lengths not in [None, []]:
            mask = lengths_to_mask(lengths, sample.device)


        # 1. time_embedding
        bs = sample.shape[1]

        def _expand_timestep(ts):
            if not torch.is_tensor(ts):
                ts = torch.tensor(ts, device=sample.device)
            ts = ts.to(sample.device)
            if ts.ndim == 0:
                ts = ts[None]
            ts = ts.reshape(-1)
            if ts.numel() == 1:
                ts = ts.expand(bs).clone()
            elif ts.numel() != bs:
                raise ValueError(f"Timestep batch mismatch: got {ts.numel()}, expected {bs}")
            return ts

        def _expand_scalar(value, default):
            if value is None:
                value = torch.full((bs,), float(default), device=sample.device, dtype=sample.dtype)
            elif not torch.is_tensor(value):
                value = torch.tensor(value, device=sample.device, dtype=sample.dtype)
            value = value.to(device=sample.device, dtype=sample.dtype)
            if value.ndim == 0:
                value = value[None]
            value = value.reshape(-1)
            if value.numel() == 1:
                value = value.expand(bs).clone()
            elif value.numel() != bs:
                raise ValueError(f"Condition batch mismatch: got {value.numel()}, expected {bs}")
            return value

        has_t_start = t_start is not None
        has_t_end = t_end is not None
        if has_t_start != has_t_end:
            raise ValueError("Both t_start and t_end must be provided together.")
        use_dual_time = has_t_start and has_t_end
        if not use_dual_time and timestep is None:
            raise ValueError("timestep is required when t_start/t_end are not provided.")

        if use_dual_time:
            t_end_values = _expand_timestep(t_end)
            t_start_values = _expand_timestep(t_start)
            #delta_t = t_end_values - t_start_values
            omega_values = _expand_scalar(omega, default=1.0)
            t_end_emb = self.time_embedding(self.time_proj(t_end_values).to(dtype=sample.dtype)).unsqueeze(0)
            t_start_emb = self.ref_time_embedding(self.ref_time_proj(t_start_values).to(dtype=sample.dtype)).unsqueeze(0)
            #t_end_emb = t_end_emb #+ self.t_end_token
            #t_start_emb = t_start_emb #+ self.t_start_token
        else:
            timesteps = _expand_timestep(timestep)
            time_emb = self.time_embedding(self.time_proj(timesteps).to(dtype=sample.dtype)).unsqueeze(0)
            time_emb = time_emb #+ self.timestep_token
            if getattr(self, 'frame_count_cond', False) and self.frame_count_mode == 'time':
                if lengths in [None, []]:
                    raise ValueError("frame_count_cond requires lengths (frame count = L+1, the decode length)")
                fc = torch.as_tensor(lengths, device=sample.device).reshape(-1).float()
                if fc.numel() != bs:
                    raise ValueError(f"frame count batch {fc.numel()} != sample batch {bs}")
                time_emb = time_emb + self.frame_count_embedding(self.frame_count_proj(fc).to(dtype=sample.dtype)).unsqueeze(0)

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

        def _scalar_token(values, proj, token_type):
            token = proj(values.unsqueeze(-1)).unsqueeze(0)
            return token + token_type

        if use_dual_time:
            omega_emb = self.omega_proj(omega_values.unsqueeze(-1)).unsqueeze(0) #+ self.omega_token
            #_scalar_token(omega_values, self.omega_proj, self.omega_token)
            #delta_t_emb = _scalar_token(delta_t, self.delta_t_proj, self.delta_t_token)
            # MeanFlow dual-time memory ordering: t_end + t_start + text + omega + delta_t.
            emb_latent = torch.cat((t_end_emb, t_start_emb, text_emb_latent, omega_emb), 0)
        else:
            emb_latent = torch.cat((time_emb, text_emb_latent), 0)



        # 4. transformer
        if self.arch == "trans_enc":
            xseq = torch.cat((sample, emb_latent), axis=0)

            xseq = self.query_pos(xseq)

            tokens = self.encoder(xseq, controlnet_residuals=controlnet_residuals, film=_film)

            sample = tokens[:sample.shape[0]]

        elif self.arch == "trans_dec":
            # Decoder architecture: separate query and memory
            # Query: noisy motion sample
            # Memory: time + text (+ z in DisCoRD case)

            # Apply position encoding to query (noisy sample)
            query = self.query_pos(sample)

            # Apply position encoding to memory (time + text/conditions)
            memory = self.mem_pos(emb_latent)

            # Decoder forward with cross-attention
            if lengths not in [None, []]:
                output = self.decoder(
                    tgt=query,
                    memory=memory,
                    tgt_key_padding_mask=~mask
                )
            else:
                output = self.decoder(
                    tgt=query,
                    memory=memory
                )

            sample = output

        else:
            raise NameError


        # 5. [batch_size, latent_dim[0], latent_dim[1]] <= [latent_dim[0], batch_size, latent_dim[1]]
        sample = sample.permute(1, 0, 2)
        if self._legacy_mode:
            return (self.latent_post(sample), )
        u_pred = self.u_head(sample)
        if self.dual_head_sigma:
            from mld.utils.alphaflow_features import valid_frame_gaussian
            T_u = sample.shape[1]
            lens = [T_u] * sample.shape[0] if lengths in [None, []] else [max(1, min(int(l), T_u)) for l in lengths]
            u_hi = self.u_head_hi(sample)
            u_pred = (valid_frame_gaussian(u_pred, lens, self.dual_head_sigma)
                      + u_hi - valid_frame_gaussian(u_hi, lens, self.dual_head_sigma))

        if return_velocity:
            v_pred = self.v_head(sample)
            return (u_pred, v_pred)
        return (u_pred, )
