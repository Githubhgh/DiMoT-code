import os
""" Adapted from
- https://github.com/atong01/conditional-flow-matching
- https://github.com/willisma/SiT
Thanks for open-sourcing! :)
"""
import math
import torch
import einops
import numpy as np
import torch.nn as nn
from tqdm import tqdm
from torch import Tensor
from typing import Optional, Union
from functools import partial
from torchdiffeq import odeint

try:
    from torch.func import jvp as torch_jvp
except ImportError:
    from torch.autograd.functional import jvp as _autograd_jvp

    def torch_jvp(func, primals, tangents):
        return _autograd_jvp(func, primals, tangents, create_graph=True, strict=False)

#from fmboost.helpers import instantiate_from_config


_ATOL = 1e-6
_RTOL = 1e-3


def pad_v_like_x(v_, x_):
    """
    Function to reshape the vector by the number of dimensions
    of x. E.g. x (bs, c, h, w), v (bs) -> v (bs, 1, 1, 1).
    """
    if isinstance(v_, float):
        return v_
    return v_.reshape(-1, *([1] * (x_.ndim - 1)))


def forward_with_cfg(latent_model_input, t, model, cfg_scale=1.0, **model_kwargs):
    """ Function to include sampling with Classifier-Free Guidance (CFG) """

    ''' old version
    if cfg_scale == 1.0:                                # without CFG
        #model_output = model(x, t, **model_kwargs)

    else:                                               # with CFG
        assert cond_key in model_kwargs, f"Condition key '{cond_key}' for CFG not found in model_kwargs"
        assert uc_cond is not None, "Unconditional condition not provided for CFG"
        kwargs = model_kwargs.copy()
        c = kwargs[cond_key]
        x_in = torch.cat([x] * 2)
        t_in = torch.cat([t] * 2)
        if uc_cond.shape[0] == 1:
            uc_cond = einops.repeat(uc_cond, '1 ... -> bs ...', bs=x.shape[0])
        c_in = torch.cat([uc_cond, c])
        kwargs[cond_key] = c_in
        model_uc, model_c = model(x_in, t_in, **kwargs).chunk(2)
        '''


    timestep_cond, controlnet_residuals = None, None
    t_start = model_kwargs.get("t_start", None)
    t_end = model_kwargs.get("t_end", None)
    if (t_start is None) != (t_end is None):
        raise ValueError("t_start and t_end must be provided together when using dual-time conditioning.")

    encoder_hidden_states = model_kwargs["text_cond"]
    denoiser_kwargs = dict(
        sample=latent_model_input,
        timestep=t,
        timestep_cond=timestep_cond,
        encoder_hidden_states=encoder_hidden_states,
        controlnet_residuals=controlnet_residuals,
    )
    if t_start is not None and t_end is not None:
        denoiser_kwargs.update(t_start=t_start, t_end=t_end)
    model_uc, model_c = model(**denoiser_kwargs)[0].chunk(2)

    model_output = model_uc + cfg_scale * (model_c - model_uc)

    return model_output


""" Schedules """


class LinearSchedule:
    def alpha_t(self, t):
        return t
    
    def alpha_dt_t(self, t):
        return 1
    
    def sigma_t(self, t):
        return 1 - t
    
    def sigma_dt_t(self, t):
        return -1

    """ Legacy functions to work with SiT Sampler """

    def compute_alpha_t(self, t):
        return self.alpha_t(t), self.alpha_dt_t(t)
    
    def compute_sigma_t(self, t):
        """Compute the noise coefficient along the path"""
        return self.sigma_t(t), self.sigma_dt_t(t)
    
    def compute_d_alpha_alpha_ratio_t(self, t):
        """Compute the ratio between d_alpha and alpha"""
        return 1 / t
    
    def compute_drift(self, x, t):
        """We always output sde according to score parametrization; """
        t = pad_v_like_x(t, x)
        alpha_ratio = self.compute_d_alpha_alpha_ratio_t(t)
        sigma_t, d_sigma_t = self.compute_sigma_t(t)
        drift = alpha_ratio * x
        diffusion = alpha_ratio * (sigma_t ** 2) - sigma_t * d_sigma_t

        return -drift, diffusion
    
    def compute_diffusion(self, x, t, form="constant", norm=1.0):
        """Compute the diffusion term of the SDE
        Args:
          x: [batch_dim, ...], data point
          t: [batch_dim,], time vector
          form: str, form of the diffusion term
          norm: float, norm of the diffusion term
        """
        t = pad_v_like_x(t, x)
        choices = {
            "constant": norm,
            "SBDM": norm * self.compute_drift(x, t)[1],
            "sigma": norm * self.compute_sigma_t(t)[0],
            "linear": norm * (1 - t),
            "decreasing": 0.25 * (norm * torch.cos(np.pi * t) + 1) ** 2,
            "increasing-decreasing": norm * torch.sin(np.pi * t) ** 2,
        }

        try: diffusion = choices[form]
        except KeyError: raise NotImplementedError(f"Diffusion form {form} not implemented")
        
        return diffusion
    
    def get_score_from_velocity(self, velocity, x, t):
        """Wrapper function: transfrom velocity prediction model to score
        Args:
            velocity: [batch_dim, ...] shaped tensor; velocity model output
            x: [batch_dim, ...] shaped tensor; x_t data point
            t: [batch_dim,] time tensor
        """
        t = pad_v_like_x(t, x)
        alpha_t, d_alpha_t = self.compute_alpha_t(t)
        sigma_t, d_sigma_t = self.compute_sigma_t(t)
        mean = x
        reverse_alpha_ratio = alpha_t / d_alpha_t
        var = sigma_t**2 - reverse_alpha_ratio * d_sigma_t * sigma_t
        score = (reverse_alpha_ratio * velocity - mean) / var
        return score
    
    def get_noise_from_velocity(self, velocity, x, t):
        """Wrapper function: transfrom velocity prediction model to denoiser
        Args:
            velocity: [batch_dim, ...] shaped tensor; velocity model output
            x: [batch_dim, ...] shaped tensor; x_t data point
            t: [batch_dim,] time tensor
        """
        t = pad_v_like_x(t, x)
        alpha_t, d_alpha_t = self.compute_alpha_t(t)
        sigma_t, d_sigma_t = self.compute_sigma_t(t)
        mean = x
        reverse_alpha_ratio = alpha_t / d_alpha_t
        var = reverse_alpha_ratio * d_sigma_t - sigma_t
        noise = (reverse_alpha_ratio * velocity - mean) / var
        return noise

    def get_velocity_from_score(self, score, x, t):
        """Wrapper function: transfrom score prediction model to velocity
        Args:
            score: [batch_dim, ...] shaped tensor; score model output
            x: [batch_dim, ...] shaped tensor; x_t data point
            t: [batch_dim,] time tensor
        """
        t = pad_v_like_x(t, x)
        drift, var = self.compute_drift(x, t)
        velocity = var * score - drift
        return velocity
    

class GVPSchedule(LinearSchedule):
    def alpha_t(self, t):
        return torch.sin(t * math.pi / 2)
    
    def alpha_dt_t(self, t):
        return 0.5 * math.pi * torch.cos(t * math.pi / 2)
    
    def sigma_t(self, t):
        return torch.cos(t * math.pi / 2)
    
    def sigma_dt_t(self, t):
        return - 0.5 * math.pi * torch.sin(t * math.pi / 2)
    
    def compute_d_alpha_alpha_ratio_t(self, t):
        """Special purposed function for computing numerical stabled d_alpha_t / alpha_t"""
        return np.pi / (2 * torch.tan(t * np.pi / 2))


""" SDE Sampler """


class StepSDE:
    """SDE solver class"""
    def __init__(self, dt, drift, diffusion, sampler_type):
        self.dt = dt
        self.drift = drift
        self.diffusion = diffusion
        self.sampler_type = sampler_type
        self.sampler_dict = {
            "euler": self.__Euler_Maruyama_step,
            "heun": self.__Heun_step,
        }

        try: self.sampler = self.sampler_dict[sampler_type]
        except: raise NotImplementedError(f"Sampler type '{sampler_type}' not implemented.")

    def __Euler_Maruyama_step(self, x, mean_x, t, model, **model_kwargs):
        w_cur = torch.randn(x.size()).to(x)
        t = torch.ones(x.size(0)).to(x) * t
        dw = w_cur * torch.sqrt(self.dt)
        drift = self.drift(x, t, model, **model_kwargs)
        diffusion = self.diffusion(x, t)
        mean_x = x + drift * self.dt
        x = mean_x + torch.sqrt(2 * diffusion) * dw
        return x, mean_x
    
    def __Heun_step(self, x, mean_x, t, model, **model_kwargs):
        w_cur = torch.randn(x.size()).to(x)
        dw = w_cur * torch.sqrt(self.dt)
        t_cur = torch.ones(x.size(0)).to(x) * t
        diffusion = self.diffusion(x, t_cur)
        xhat = x + torch.sqrt(2 * diffusion) * dw
        K1 = self.drift(xhat, t_cur, model, **model_kwargs)
        xp = xhat + self.dt * K1
        K2 = self.drift(xp, t_cur + self.dt, model, **model_kwargs)
        return xhat + 0.5 * self.dt * (K1 + K2), xhat # at last time point we do not perform the heun step

    def __call__(self, x, mean_x, t, model, **model_kwargs):
        return self.sampler(x, mean_x, t, model, **model_kwargs)
    

class FlowSDE:
    def __init__(self, schedule, sample_eps=0):
        """ Sampler class for the FlowModel """
        self.sample_eps = sample_eps        # velocity & [GVP, LINEAR] is stable everywhere, hence 0
        self.schedule = schedule

    def drift(self, x, t, model, **model_kwargs):
        model_output = model(x, t, **model_kwargs)
        assert model_output.shape == x.shape, "Output shape from ODE solver must match input shape"
        return model_output
    
    def score(self, x, t, model, **model_kwargs):
        # we only train velocity, hence only need to compute score from velocity
        score_out = self.schedule.get_score_from_velocity(model(x, t, **model_kwargs), x, t)
        return score_out

    def check_interval(self, diffusion_form="sigma", reverse=False, last_step_size=0.04):
        t0 = 0
        t1 = 1
        eps = self.sample_eps
        if (isinstance(self.schedule, GVPSchedule) or isinstance(self.schedule, LinearSchedule)):
            # avoid numerical issue by taking a first semi-implicit step
            t0 = eps if diffusion_form == "SBDM" else 0
            t1 = 1 - eps if last_step_size == 0 else 1 - last_step_size
        
        if reverse:
            t0, t1 = 1 - t0, 1 - t1

        return t0, t1

    def __get_sde_diffusion_and_drift(
        self,
        diffusion_form="SBDM",
        diffusion_norm=1.0,
    ):

        def diffusion_fn(x, t):
            diffusion = self.schedule.compute_diffusion(x, t, form=diffusion_form, norm=diffusion_norm)
            return diffusion
        
        sde_drift = \
            lambda x, t, model, **kwargs: \
                self.drift(x, t, model, **kwargs) + diffusion_fn(x, t) * self.score(x, t, model, **kwargs)
    
        sde_diffusion = diffusion_fn

        return sde_drift, sde_diffusion
    
    def last_step(
        self,
        x,
        t,
        model,
        sde_drift,
        last_step,
        last_step_size,
        **model_kwargs
    ):
        """Get the last step function of the SDE solver"""
    
        if last_step is None:
            return x
        
        elif last_step == "Mean":
            return x + sde_drift(x, t, model, **model_kwargs) * last_step_size
        
        elif last_step == "Tweedie":
            alpha = self.schedule.compute_alpha_t # simple aliasing; the original name was too long
            sigma = self.schedule.compute_sigma_t
            # return x / alpha(t)[0] + (sigma(t)[0] ** 2) / alpha(t)[0] * self.score(x, t, model, **model_kwargs)
            raise NotImplementedError("Tweedie last step seems weird (alpha(t) is indexed twice?!?)")
        
        elif last_step == "Euler":
            return x + self.drift(x, t, model, **model_kwargs) * last_step_size
        
        else:
            raise NotImplementedError(f"Last step '{last_step}' not implemented.")
    
    def sample(
        self,
        init,
        model,
        sampling_method="euler",
        diffusion_form="sigma",
        diffusion_norm=1.0,
        last_step="Mean",
        last_step_size=0.04,
        num_steps=250,
        progress=True,
        return_intermediates=False,
        cfg_scale=1.0,
        uc_cond=None,
        cond_key="y",
        **model_kwargs
    ):
        """
        Args:
        - sampling_method: type of sampler used in solving the SDE; default to be Euler-Maruyama
        - diffusion_form: function form of diffusion coefficient; default to be matching SBDM
        - diffusion_norm: function magnitude of diffusion coefficient; default to 1
        - last_step: type of the last step; default to identity
        - last_step_size: size of the last step; default to match the stride of 250 steps over [0,1]
        - num_steps: total integration step of SDE
        """
        if last_step is None:
            last_step_size = 0.0

        sde_drift, sde_diffusion = self.__get_sde_diffusion_and_drift(
            diffusion_form=diffusion_form, diffusion_norm=diffusion_norm,
        )

        t0, t1 = self.check_interval(diffusion_form=diffusion_form, reverse=False, last_step_size=last_step_size)
        ts = torch.linspace(t0, t1, num_steps).to(init.device)
        dt = ts[1] - ts[0]

        # enable classifier-free guidance 
        model_forward_fn = partial(forward_with_cfg, model=model, cfg_scale=cfg_scale, uc_cond=uc_cond, cond_key=cond_key)

        """ forward loop of sde """
        sampler = StepSDE(dt=dt, drift=sde_drift, diffusion=sde_diffusion, sampler_type=sampling_method)
        
        # sample
        x = init
        mean_x = init
        xs = []
        for ti in tqdm(ts[:-1], disable=not progress, desc="SDE sampling", total=num_steps, initial=1):
            with torch.no_grad():
                x, mean_x = sampler(x, mean_x, ti, model_forward_fn, **model_kwargs)
                xs.append(x)
        
        # make last step
        t_last = torch.ones(x.size(0), device=x.device) * t1
        x = self.last_step(
            x=xs[-1], t=t_last,
            model=model_forward_fn,
            sde_drift=sde_drift,
            last_step=last_step,
            last_step_size=last_step_size,
            **model_kwargs
        )
        xs.append(x)

        assert len(xs) == num_steps, "Samples does not match the number of steps"

        if return_intermediates:
            return xs
        return xs[-1]
    

""" Flow Sampling Utilities """


class FlowSampler:
    """Utility class for flow-based sampling operations"""
    
    def __init__(self, flow_scheduler, denoiser, guidance_scale=1.0):
        self.flow_scheduler = flow_scheduler
        self.denoiser = denoiser
        self.guidance_scale = guidance_scale
    
    def ode_fn(self, latent_model_input, t, encoder_hidden_states, cfg_scale, lengths):
        """ODE function for flow matching"""
        _wl = float(os.environ.get('LEN_CFG_W', '1'))  # 2026-11-18 (eval port of LATFEB2 SL arm): u = u_noL + w (u_L - u_noL), both text-CFG'd; w=1 -> plain
        if lengths is not None and _wl != 1.0:
            _u = lambda ll: self.ode_fn(latent_model_input, t, encoder_hidden_states, cfg_scale, ll)
            os.environ['LEN_CFG_W'] = '1'
            try: uL, u0 = _u(lengths), _u([0] * len(list(lengths)))
            finally: os.environ['LEN_CFG_W'] = str(_wl)
            return u0 + _wl * (uL - u0)
        # Compute the noise prediction with classifier-free guidance
        do_cfg = cfg_scale > 1.0
        latent = (torch.cat([latent_model_input] * 2) if do_cfg else latent_model_input)
        lengths = (torch.cat([torch.tensor(lengths)] * 2) if do_cfg else torch.tensor(lengths))
        model_output = self.denoiser(
            sample=latent,
            timestep=t,
            timestep_cond=None,
            encoder_hidden_states=encoder_hidden_states,
            lengths=lengths.tolist()
            )[0]
        
        if do_cfg:
            model_uc, model_c = model_output.chunk(2)
            # 2026-11-18 (user: CFG on part of the sampling steps only): LAT_CFG_TMAX=x -> text CFG only for t <= x (t: 0 = noise, 1 = data), plain conditional after
            _tmax = os.environ.get('LAT_CFG_TMAX')
            _w = cfg_scale if (_tmax is None or float(t) <= float(_tmax) + 1e-6) else 1.0
            model_output = model_uc + _w * (model_c - model_uc)
        
        return model_output
    
    def reverse_sample(self, encoder_hidden_states, latent_dim, num_steps=10, 
                      method='rk4', lengths=None, cfg_scale=None, use_sde=False):
        """
        Reverse sampling from noise to data
        
        Args:
            encoder_hidden_states: Conditional embeddings
            latent_dim: Tuple of (n_tokens, feature_dim)
            num_steps: Number of integration steps
            method: ODE solver method
            cfg_scale: Classifier-free guidance scale
            use_sde: Whether to use SDE sampling
        """
        if cfg_scale is None:
            cfg_scale = self.guidance_scale
        
        do_cfg = cfg_scale > 1.0
        bsz = encoder_hidden_states.shape[0]
        if do_cfg:
            bsz = bsz // 2
        
        # Initialize latents
        latent_model_input = torch.randn(
            (bsz, latent_dim[0], latent_dim[1]),
            device=encoder_hidden_states.device,
            dtype=torch.float,
        )
        
        # Create timesteps
        t = torch.linspace(0, 1, num_steps, dtype=latent_model_input.dtype).to(
            latent_model_input.device)
        
        # Wrapper function for ODE solver
        def wrapped_ode_fn(t, y):
            return self.ode_fn(y, t, encoder_hidden_states, cfg_scale, lengths)
        
        # Integrate ODE
        results = odeint(
            wrapped_ode_fn,
            latent_model_input,
            t,
            method=method,
            atol=_ATOL,
            rtol=_RTOL
        )
        
        return results[-1]
    
    def add_noise(self, x1, x0=None):
        """
        Add noise for flow matching training
        
        Args:
            x1: [bs, n_tokens, latent_dim] data (ending point)
            x0: [bs, n_tokens, latent_dim] noise (starting point)
        
        Returns:
            xt: Intermediate point
            ut: Vector field
            t: Timesteps
            x0: Initial noise
        """
        if x0 is None:
            x0 = torch.randn_like(x1)
        
        bs, dev, dtype = x1.shape[0], x1.device, x1.dtype
        
        # Sample time t from uniform distribution U(0, 1)
        t = torch.rand(bs, device=dev, dtype=dtype)
        
        # Sample xt and ut using the flow scheduler
        xt = self.flow_scheduler.compute_xt(x0=x0, x1=x1, t=t)
        ut = self.flow_scheduler.compute_ut(x0=x0, x1=x1, t=t)
        
        return xt, ut, t, x0
    
    def predicted_origin(self, model_output, noise_init, noisy_latents, timesteps):
        """Predict x0 from velocity prediction (Flow Matching)
        
        Args:
            model_output: Velocity prediction v_t
            noise_init: Initial noise x_0
            noisy_latents: Current noisy sample x_t
            timesteps: Current timestep t (continuous [0,1])
        
        Returns:
            x_0: Predicted clean data
        """
        # For flow: v = dx/dt = (x1 - x0)
        # Therefore: x1 = x0 + v = noise_init + model_output
        return model_output + noise_init


class MeanFlowSampler:
    """α-Flow / MeanFlow training + 1-step inference utilities.

    Training strictly follows the original AlphaFlow paper design:
      Each batch is split into two groups processed in parallel every step:
        - FM samples (ratio_fm fraction):  t_next = t, dt = 0.
              Target = v_cfg (CFG-guided instantaneous velocity, no JVP needed).
        - MF samples ((1-ratio_fm) fraction):  t > t_next, dt = alpha*(t-t_next).
              mask_c (alpha→0, dt→0): target via JVP (continuous approximation).
              mask_d (alpha>0, dt>0): target via discrete approximation (extra no-grad forward).

    Adaptive loss weights: mask_c → 1.0, mask_d → alpha, each divided by (per_sample_loss + c).
    alpha decays 1→0 via sigmoid over [k_s, k_e].  FM samples provide a stable anchor throughout.
    """

    def __init__(
        self,
        denoiser,
        k_s=150000,
        k_e=250000,
        gamma=25.0,
        eta=0.005,
        cfg_dropout_prob=0.1,
        omega_min=1.0,
        omega_max=8.0,
        ratio_fm=0.5,
        clamp_utgt=4.0,
        v_loss_weight=1.0,
        inference_omega=3.0,
        cfg_scale=None,
        cfg_ratio=None,
        curriculum="sigmoid",
        lowfreq_weight=0.0,
        endpoint_fraction=0.125,
        uncond_teacher_omega_one=False,
        no_length_mask=False,
        imf_tangent=False,
        endpoint_gt_weight=0.0,
        endpoint_gt_fraction=0.25,
        endpoint_smooth_sigma=0.0,
        endpoint_smooth_channels="all",
        noise_scale=1.0,
        endpoint_time_fraction=0.0,
        skeleton_project=False,
        skel_mean=None,
        skel_std=None,
        endpoint_loss="mse",
        noise_tau=0.0,
        endpoint_feat_loss="mse",
        endpoint_use_feat=True,
        endpoint_use_diff=True,
        smoothl1_beta=1.0,
        uv_dual_head=False,
        endpoint_bone_weight=0.0,
        endpoint_pv_weight=0.0,
        endpoint_pv_beta_cm=1.0,
    ):
        if curriculum not in {"sigmoid", "linear", "direct_mf"}:
            raise ValueError("Unknown AlphaFlow curriculum")
        if not math.isfinite(lowfreq_weight) or lowfreq_weight < 0:
            raise ValueError("lowfreq_weight must be finite and nonnegative")
        if not math.isfinite(endpoint_fraction) or not 0 < endpoint_fraction <= 1:
            raise ValueError("endpoint_fraction must be in (0, 1]")
        if not 0 <= ratio_fm <= 1:
            raise ValueError("ratio_fm must be in [0, 1]")
        self.curriculum = curriculum
        self.lowfreq_weight = float(lowfreq_weight)
        self.endpoint_fraction = float(endpoint_fraction)
        # CFG-bootstrap fix: cond-dropped samples are trained with omega=1, so query the no-grad
        # unconditional teacher with omega=1 too (default False = original behaviour).
        self.uncond_teacher_omega_one = bool(uncond_teacher_omega_one)
        # Length-free decoder network (residfix3 R4nNL): every denoiser call (prediction, no-grad teacher,
        # JVP, inference) runs WITHOUT the key-padding mask; the loss mask / anchor / final crop still use
        # the true length (default False = original behaviour).
        self.no_length_mask = bool(no_length_mask)
        # residfix4: iMF-style JVP tangent (the network's own instantaneous velocity u(z,t,t), no grad, eval mode)
        self.imf_tangent = bool(imf_tangent)
        # 2026-11-14 (user, arms C/D): historical u/v dual-head MeanFlow (ILD_251210 7eda8e5 / 99fa395). The auxiliary
        # v head (denoiser.v_head, same trunk) predicts the instantaneous velocity with its own adaptively-normalised MSE
        # to v_target (weight v_loss_weight), and its stop-gradient output is the JVP tangent of the u head. Inference
        # still calls only the u head once.
        self.uv_dual_head = bool(uv_dual_head)
        # 2026-11-14 (user): extra endpoint term = per-frame bone-length MSE of the one-step output vs GT (both people,
        # 42 bones, valid frames, in cm^2), own adaptive normalisation like the other terms; 0 = off.
        self.endpoint_bone_weight = float(endpoint_bone_weight)
        if self.endpoint_bone_weight and (skel_mean is None or skel_std is None):
            raise ValueError("endpoint_bone_weight needs the normalizer mean/std")
        # 2026-11-16 (user, P1): position-velocity consistency of the one-step output (endpoint rows): SmoothL1 (beta in
        # cm) between the predicted positions' frame difference and the predicted velocity channels, own adaptive
        # normalisation like the other endpoint terms; needs no GT. 0 = off (previous behaviour).
        self.endpoint_pv_weight, self.endpoint_pv_beta_cm = float(endpoint_pv_weight), float(endpoint_pv_beta_cm)
        if not math.isfinite(self.endpoint_pv_weight) or self.endpoint_pv_weight < 0 or self.endpoint_pv_beta_cm <= 0:
            raise ValueError("endpoint_pv_weight must be >= 0 and endpoint_pv_beta_cm > 0")
        if self.endpoint_pv_weight and (skel_mean is None or skel_std is None):
            raise ValueError("endpoint_pv_weight needs the normalizer mean/std")
        if self.uv_dual_head and self.imf_tangent:
            raise ValueError("uv_dual_head and imf_tangent choose different JVP tangents; enable only one")
        # residfix4: direct supervision of the shipped one-step output eps - u(eps; t=1, r=0) against the target
        self.endpoint_gt_weight = float(endpoint_gt_weight)
        # 2026-11-13: control for endpoint GT - this fraction of the batch (taken from the MF half) is forced to the
        # deployed query (t=1, r=0) but keeps the ORIGINAL AlphaFlow/MeanFlow target and weighting (no new loss).
        if not math.isfinite(endpoint_time_fraction) or not 0 <= endpoint_time_fraction <= 1:
            raise ValueError("endpoint_time_fraction must be in [0, 1]")
        self.endpoint_time_fraction = float(endpoint_time_fraction)
        # 2026-11-14 (user): skeleton-consistent output layer on the one-step output (endpoint branch; deployment applies
        # the same projection), energy-score endpoint loss, temporally correlated (OU / AR(1)) source noise.
        self.skeleton_project = bool(skeleton_project)
        if self.skeleton_project and (skel_mean is None or skel_std is None):
            raise ValueError("skeleton_project needs the normalizer mean/std")
        self.skel_mean, self.skel_std = skel_mean, skel_std
        if endpoint_loss not in {"mse", "energy"}:
            raise ValueError("endpoint_loss must be 'mse' or 'energy'")
        self.endpoint_loss = str(endpoint_loss)
        if not math.isfinite(noise_tau) or noise_tau < 0:
            raise ValueError("noise_tau must be finite and nonnegative")
        self.noise_tau = float(noise_tau)
        self._ou_cache = {}
        # 2026-11-14 (user, loss ablations of the MSE endpoint): feature term MSE or SmoothL1 (VAE default beta 1.0),
        # and switches to drop the feature term or the position-difference term (normalisation rule unchanged).
        if endpoint_feat_loss not in {"mse", "smoothl1"}:
            raise ValueError("endpoint_feat_loss must be 'mse' or 'smoothl1'")
        if not (endpoint_use_feat or endpoint_use_diff):
            raise ValueError("At least one endpoint term is required")
        self.endpoint_feat_loss, self.smoothl1_beta = str(endpoint_feat_loss), float(smoothl1_beta)
        self.endpoint_use_feat, self.endpoint_use_diff = bool(endpoint_use_feat), bool(endpoint_use_diff)
        self.endpoint_gt_fraction = float(endpoint_gt_fraction)
        # 2026-11-13: supervise the DEPLOYED output = fixed valid-frame Gaussian of the one-step output
        # (sigma 0 = off = previous behaviour); channels "all" or "position".
        if not math.isfinite(endpoint_smooth_sigma) or endpoint_smooth_sigma < 0:
            raise ValueError("endpoint_smooth_sigma must be finite and nonnegative")
        self.endpoint_smooth_sigma = float(endpoint_smooth_sigma)
        self.endpoint_smooth_channels = str(endpoint_smooth_channels)
        # 2026-11-13: std of the motion-space source noise (1 = original). Applied consistently to the training
        # interpolant / velocity target (x0 = noise_scale * eps), the endpoint-supervision query and inference.
        if not math.isfinite(noise_scale) or noise_scale <= 0:
            raise ValueError("noise_scale must be finite and positive")
        self.noise_scale = float(noise_scale)
        self.denoiser = denoiser
        # k_s / k_e may be None at construction time; on_train_start resolves them.
        self.k_s = int(k_s) if k_s is not None else None
        self.k_e = int(k_e) if k_e is not None else None
        self.gamma = float(gamma)
        self.eta = float(eta)
        # Backward-compatible aliases.
        if cfg_ratio is not None and cfg_dropout_prob == 0.1:
            cfg_dropout_prob = cfg_ratio
        if cfg_scale is not None and inference_omega == 3.0:
            inference_omega = cfg_scale

        self.cfg_dropout_prob = float(cfg_dropout_prob)
        self.omega_min = float(omega_min)
        self.omega_max = float(omega_max)
        self.ratio_fm = float(ratio_fm)
        self.clamp_utgt = float(clamp_utgt)
        self.v_loss_weight = float(v_loss_weight)  # kept for backward compat
        self.inference_omega = float(inference_omega)

    def get_alpha(self, current_step: int) -> float:
        """α-Flow curriculum schedule: returns α ∈ [0, 1] for the current training step."""
        if self.curriculum == "direct_mf":
            return 0.0
        if self.k_s is None or self.k_e is None:
            raise RuntimeError(
                "MeanFlowSampler.k_s / k_e are not set yet. "
                "They are resolved in on_train_start(); do not call training_losses before training begins."
            )
        if self.curriculum == "linear":
            if self.k_s != 0 or self.k_e < 2 or not 0 < self.eta < 1:
                raise ValueError("Linear curriculum requires k_s=0, k_e>=2, 0<eta<1")
            # Updates 0..k_e-1 include both 1 and eta; update k_e is exact MF.
            if current_step >= self.k_e:
                return 0.0
            return 1.0 - (1.0 - self.eta) * max(0, current_step) / (self.k_e - 1)
        if current_step < self.k_s:
            return 1.0
        interval = self.k_e - self.k_s
        if current_step > self.k_e or interval <= 0:
            return 0.0
        scale = 1.0 / interval
        offset = -(self.k_s + self.k_e) / 2.0 / interval
        # Negate so sigmoid goes 1→0 (α=1 at k_s, α=0 at k_e)
        alpha = torch.sigmoid(torch.tensor(-(scale * current_step + offset) * self.gamma)).item()
        if alpha > (1.0 - self.eta):
            return 1.0
        elif alpha < self.eta:
            return 0.0
        return alpha

    def _color_time(self, n):
        """AR(1) / OU colouring along the time axis (dim 1): cov[i, j] = exp(-|i - j| / noise_tau), unit marginal variance."""
        if not self.noise_tau:
            return n
        T = n.shape[1]
        key = (T, n.device, n.dtype)
        if key not in self._ou_cache:
            rho = math.exp(-1.0 / self.noise_tau)
            idx = torch.arange(T, device=n.device, dtype=torch.float64)
            Lm = torch.tril(rho ** (idx[:, None] - idx[None, :]).clamp(min=0))
            Lm[:, 1:] *= math.sqrt(1.0 - rho * rho)
            self._ou_cache[key] = torch.tril(Lm).to(n.dtype)
        return torch.einsum('tk,bk...->bt...', self._ou_cache[key], n)

    def _noise_like(self, ref):
        return self._color_time(torch.randn_like(ref)) * self.noise_scale

    def _project(self, x, lengths):
        if not self.skeleton_project:
            return x
        from mld.utils.alphaflow_features import skeleton_project
        return skeleton_project(x, lengths, self.skel_mean, self.skel_std)

    def _sample_time_pairs(self, batch_size, device, dtype):
        t1 = torch.rand(batch_size, device=device, dtype=dtype)
        t2 = torch.rand(batch_size, device=device, dtype=dtype)
        t = torch.maximum(t1, t2)
        r = torch.minimum(t1, t2)
        return t, r

    def _sample_cfg_scale(self, batch_size, device, dtype):
        omega_span = max(0.0, self.omega_max - self.omega_min)
        if omega_span == 0.0:
            return torch.full((batch_size,), self.omega_min, device=device, dtype=dtype)
        return self.omega_min + omega_span * torch.rand(batch_size, device=device, dtype=dtype)

    def _expand_condition_scalar(self, value, batch_size, device, dtype, default):
        if value is None:
            value = torch.full((batch_size,), float(default), device=device, dtype=dtype)
        elif not torch.is_tensor(value):
            value = torch.tensor(value, device=device, dtype=dtype)
        value = value.to(device=device, dtype=dtype)
        if value.ndim == 0:
            value = value[None]
        value = value.reshape(-1)
        if value.numel() == 1:
            value = value.expand(batch_size).clone()
        elif value.numel() != batch_size:
            raise ValueError(f"Condition batch mismatch: got {value.numel()}, expected {batch_size}")
        return value

    def _model_forward(
        self,
        sample,
        t_end,
        t_start,
        encoder_hidden_states,
        lengths=None,
        omega=None,
        return_velocity=False,
    ):
        outputs = self.denoiser(
            sample=sample,
            timestep=t_end,
            t_start=t_start,
            t_end=t_end,
            omega=omega,
            return_velocity=return_velocity,
            timestep_cond=None,
            encoder_hidden_states=encoder_hidden_states,
            lengths=None if self.no_length_mask else lengths,
        )
        return outputs if return_velocity else outputs[0]

    def training_losses(self, x1, cond_emb=None, uncond_emb=None, lengths=None, current_step=0, seq_mask=None, paired=None):
        """
        α-Flow training losses, strictly following the original AlphaFlow paper.

        Each batch is split into:
          FM samples (ratio_fm):        t_next = t, dt = 0.
                                        Target = v_cfg (no JVP needed).
          MF samples (1-ratio_fm):      t > t_next, dt = alpha*(t-t_next).
            mask_c (alpha→0, dt→0):     target via JVP (continuous path).
            mask_d (alpha>0, dt>0):     target via discrete approximation (extra no-grad forward).

        Loss weights: mask_c → 1.0,  mask_d → alpha,  both divided by (per_sample_loss + c).

        Args:
            seq_mask: optional float/bool [bs, T, 1] padding mask (DisCoRD path).

        Returns dict with:
            model_pred_u:   main prediction (for logging/monitoring)
            model_pred_v:   None (no auxiliary head in original design)
            target_v:       detached mean-velocity target
            alphaflow_loss: adaptively-weighted scalar loss
            v_loss_weight:  0.0
        """
        alpha = self.get_alpha(current_step)

        x0 = self._noise_like(x1)
        bs, dev, dtype = x1.shape[0], x1.device, x1.dtype

        if cond_emb is None:
            raise ValueError("cond_emb must be provided for MeanFlow training.")
        if uncond_emb is None:
            raise ValueError("uncond_emb must be provided for MeanFlow training.")

        # ── Split batch: FM vs MF ─────────────────────────────────────────────
        bs_fm = min(bs, max(1, int(bs * self.ratio_fm))) if self.ratio_fm > 0 else 0
        bs_mf = bs - bs_fm

        # FM samples: single time point, dt = 0
        t_fm      = torch.rand(bs_fm, device=dev, dtype=dtype)
        t_next_fm = t_fm.clone()

        # MF samples: time interval, dt = alpha * span
        t1_mf     = torch.rand(bs_mf, device=dev, dtype=dtype)
        t2_mf     = torch.rand(bs_mf, device=dev, dtype=dtype)
        t_mf      = torch.maximum(t1_mf, t2_mf)
        t_next_mf = torch.minimum(t1_mf, t2_mf)
        if self.endpoint_time_fraction:
            n_ep = min(bs_mf, math.ceil(bs * self.endpoint_time_fraction))
            t_mf[:n_ep], t_next_mf[:n_ep] = 1.0, 0.0

        t_all      = torch.cat([t_fm, t_mf])                              # [bs]
        t_next_all = torch.cat([t_next_fm, t_next_mf])                    # [bs]
        dt_all     = torch.cat([
            torch.zeros(bs_fm, device=dev, dtype=dtype),
            alpha * (t_mf - t_next_mf),
        ])                                                                 # [bs]

        # ── Build noisy samples z_t ───────────────────────────────────────────
        t_pad = pad_v_like_x(t_all, x1)
        z     = (1.0 - t_pad) * x1 + t_pad * x0
        v_raw = x0 - x1                                                    # [bs, ...]

        # ── CFG-guided velocity target v_target ───────────────────────────────
        drop_mask   = torch.rand(bs, device=dev) < self.cfg_dropout_prob
        cond_mask_b = drop_mask.reshape(bs, 1, 1)
        train_cond  = torch.where(cond_mask_b, uncond_emb, cond_emb)
        omega       = self._sample_cfg_scale(bs, dev, dtype)
        omega_train = torch.where(drop_mask, torch.ones_like(omega), omega)

        with torch.no_grad():
            u_uncond = self._model_forward(
                sample=z, t_end=t_all, t_start=t_all,    # r = t: instantaneous query
                encoder_hidden_states=uncond_emb,
                lengths=lengths, omega=torch.ones_like(omega) if self.uncond_teacher_omega_one else omega,
            )

        omega_pad   = pad_v_like_x(omega, v_raw)
        v_guided    = omega_pad * v_raw + (1.0 - omega_pad) * u_uncond
        drop_mask_v = drop_mask.reshape(bs, *([1] * (v_raw.ndim - 1)))
        v_target    = torch.where(drop_mask_v, v_raw, v_guided)           # [bs, ...]

        # ── Split into mask_c / mask_d ────────────────────────────────────────
        _eps_dt = 1e-7
        mask_c  = dt_all < _eps_dt    # bool [bs]: FM + MF when alpha≈0
        mask_d  = ~mask_c             # bool [bs]: MF when alpha>0

        # u/v dual head: the main (grad) forward runs first so its v-head output can serve as the JVP tangent
        v_pred = None
        if self.uv_dual_head:
            u_pred, v_pred = self._model_forward(
                sample=z, t_end=t_all, t_start=t_next_all,
                encoder_hidden_states=train_cond,
                lengths=lengths, omega=omega_train, return_velocity=True,
            )

        mean_velocity = torch.empty_like(z)

        def _sub_len(src, mask):
            """Index a Python list with a bool tensor."""
            if src is None:
                return None
            mask_list = mask.cpu().tolist()
            return [l for l, m in zip(src, mask_list) if m]

        with torch.no_grad():
            # ── mask_c path ───────────────────────────────────────────────────
            # FM sub-samples (t_next = t):  target = v_target  (no JVP)
            # MF sub-samples (t_next ≠ t, alpha→0):  target via JVP
            if mask_c.any():
                z_c    = z[mask_c]
                t_c    = t_all[mask_c]
                tn_c   = t_next_all[mask_c]
                vt_c   = v_target[mask_c]
                cond_c = train_cond[mask_c]
                ow_c   = omega_train[mask_c]
                len_c  = _sub_len(lengths, mask_c)

                mv_c = vt_c.clone()    # FM samples: plain v_target

                # JVP for MF-in-mask_c where t_next ≠ t
                jvp_sel = (t_c - tn_c) > 0
                if jvp_sel.any():
                    z_j    = z_c[jvp_sel]
                    t_j    = t_c[jvp_sel]
                    tn_j   = tn_c[jvp_sel]
                    vt_j   = vt_c[jvp_sel]
                    cond_j = cond_c[jvp_sel]
                    ow_j   = ow_c[jvp_sel]
                    len_j  = _sub_len(len_c, jvp_sel) if len_c is not None else None

                    # JVP: d/deps net(z+eps*v, t_next, t+eps)|eps=0
                    #      = ∂u/∂z·v_target + ∂u/∂t
                    # target = v_target - (t-t_next) * JVP
                    def wrap_fn(z_in, t_next_in, t_in):
                        return self._model_forward(
                            sample=z_in, t_end=t_in, t_start=t_next_in,
                            encoder_hidden_states=cond_j,
                            lengths=len_j, omega=ow_j,
                        )

                    tangent_j = vt_j
                    if self.imf_tangent:
                        was_training = self.denoiser.training
                        self.denoiser.eval()
                        with torch.no_grad():
                            tangent_j = self._model_forward(
                                sample=z_j, t_end=t_j, t_start=t_j, encoder_hidden_states=cond_j,
                                lengths=len_j, omega=ow_j,
                            )
                        self.denoiser.train(was_training)
                    if self.uv_dual_head:
                        tangent_j = v_pred.detach()[mask_c][jvp_sel]
                    _, dudt = torch_jvp(
                        wrap_fn,
                        (z_j, tn_j, t_j),
                        (tangent_j, torch.zeros_like(tn_j), torch.ones_like(t_j)),
                    )
                    dt_j_pad      = pad_v_like_x(t_j - tn_j, z_j)
                    mv_c[jvp_sel] = vt_j - dt_j_pad * dudt

                mean_velocity[mask_c] = mv_c

            # ── mask_d path: discrete approximation ───────────────────────────
            # Step dt along flow, query mean velocity from the new position:
            #   z' = z - dt * v_target
            #   u_next = net(z', t-dt, t_next)
            #   target = (dt*v_target + (t-dt-t_next)*u_next) / (t-t_next)
            if mask_d.any():
                z_d    = z[mask_d]
                t_d    = t_all[mask_d]
                tn_d   = t_next_all[mask_d]
                dt_d   = dt_all[mask_d]
                vt_d   = v_target[mask_d]
                cond_d = train_cond[mask_d]
                ow_d   = omega_train[mask_d]
                len_d  = _sub_len(lengths, mask_d)

                dt_d_pad = pad_v_like_x(dt_d, z_d)
                z_step   = z_d - dt_d_pad * vt_d       # stepped state
                t_step   = t_d - dt_d                   # new upper time

                valid    = (t_step - tn_d) > _eps_dt    # guard degenerate spans
                u_next   = torch.zeros_like(vt_d)
                if valid.any():
                    u_next[valid] = self._model_forward(
                        sample=z_step[valid],
                        t_end=t_step[valid], t_start=tn_d[valid],
                        encoder_hidden_states=cond_d[valid],
                        lengths=_sub_len(len_d, valid) if len_d is not None else None,
                        omega=ow_d[valid],
                    )

                span_pad   = pad_v_like_x(t_d - tn_d, z_d)
                remain_pad = pad_v_like_x(t_d - dt_d - tn_d, z_d)
                mv_d       = (dt_d_pad * vt_d + remain_pad * u_next) / span_pad
                mv_d       = torch.clamp(mv_d, -self.clamp_utgt, self.clamp_utgt)
                mean_velocity[mask_d] = mv_d

        # ── Main prediction (single forward pass, full batch) ─────────────────
        if not self.uv_dual_head:
            u_pred = self._model_forward(
                sample=z, t_end=t_all, t_start=t_next_all,
                encoder_hidden_states=train_cond,
                lengths=lengths, omega=omega_train,
            )

        # ── Adaptive loss ─────────────────────────────────────────────────────
        _c    = 1e-3
        _dims = list(range(1, x1.ndim))

        def _mse(diff):
            """Per-sample MSE, optionally masked to exclude padded timesteps."""
            if seq_mask is None:
                return diff.pow(2).mean(dim=_dims)
            m       = seq_mask.to(diff.dtype)
            n_valid = m.sum(dim=_dims).clamp(min=1) * diff.shape[-1]
            return (diff.pow(2) * m).sum(dim=_dims) / n_valid

        loss_unscaled  = _mse(u_pred - mean_velocity.detach())             # [bs]
        weight_raw     = torch.where(
            mask_d,
            torch.full_like(loss_unscaled, float(alpha)),
            torch.ones_like(loss_unscaled),
        )                                                                   # [bs]
        weight         = weight_raw / (loss_unscaled.detach() + _c)
        alphaflow_loss = (weight * loss_unscaled).mean()
        v_head_raw = x1.new_zeros(())
        if self.uv_dual_head:
            # auxiliary instantaneous-velocity loss, same masked MSE and same per-sample adaptive normalisation as the
            # u loss (99fa395 rule: n_i * d_i / (d_i.detach() + 1e-3), n_i = v_loss_weight), on every row
            v_unscaled = _mse(v_pred - v_target.detach())
            alphaflow_loss = alphaflow_loss + self.v_loss_weight * (v_unscaled / (v_unscaled.detach() + _c)).mean()
            v_head_raw = v_unscaled.detach().mean()

        # FM/MF identity is the sampled interval, NOT mask_c (which includes MF
        # at alpha=0). Log sums/counts so empty branches remain unambiguous.
        fm_mask = torch.arange(bs, device=dev) < bs_fm
        diagnostics = {"alpha": x1.new_tensor(alpha)}
        for name, mask in (("fm", fm_mask), ("mf", ~fm_mask),
                           ("continuous", mask_c), ("discrete", mask_d)):
            diagnostics[name + "_raw_sum"] = loss_unscaled[mask].detach().sum()
            diagnostics[name + "_count"] = mask.sum().detach()
        lowfreq = x1.new_zeros(())
        endpoint_count = 0
        if self.lowfreq_weight:
            if lengths is None:
                raise ValueError("Low-frequency residual penalty requires valid lengths")
            from mld.utils.alphaflow_features import low_frequency_energy, interhuman_position_residual
            endpoint_count = max(1, math.ceil(bs * self.endpoint_fraction))
            # Dedicated r=0,t=1 branch: y_hat = epsilon-u(epsilon,0,1).
            # Reuse independent Gaussian noise; do not change main time/CFG draws.
            # Fork only for dropout, preserving the outer training RNG stream.
            devices = [x1.device.index] if x1.is_cuda else []
            with torch.random.fork_rng(devices=devices):
                eps = x0[:endpoint_count]
                ones = torch.ones(endpoint_count, device=dev, dtype=dtype)
                endpoint_u = self._model_forward(
                    sample=eps, t_end=ones, t_start=torch.zeros_like(ones),
                    encoder_hidden_states=cond_emb[:endpoint_count],
                    lengths=lengths[:endpoint_count], omega=ones * self.inference_omega,
                )
                lowfreq = low_frequency_energy(interhuman_position_residual(eps - endpoint_u), lengths[:endpoint_count])
            alphaflow_loss = alphaflow_loss + self.lowfreq_weight * lowfreq
        endpoint_gt_feat, endpoint_gt_diff = x1.new_zeros(()), x1.new_zeros(())
        if self.endpoint_gt_weight:
            if seq_mask is None or lengths is None:
                raise ValueError("Endpoint GT supervision requires lengths and a valid-frame mask")
            from mld.utils.alphaflow_features import interhuman_position_residual
            n_e = max(1, math.ceil(bs * self.endpoint_gt_fraction))
            # 2026-11-14: endpoint supervision compares x_hat(z) with x1, so only rows whose z encodes x1 qualify
            # (generated-latent rows are excluded); n_e may shrink if few paired rows exist.
            rows = torch.arange(bs, device=dev) if paired is None else torch.nonzero(paired.to(dev)).flatten()
            sel = rows[:n_e]
            if len(sel) == 0:
                raise ValueError("Endpoint supervision needs at least one paired row")
            n_e = len(sel)
            x1_e, cond_e, mask_e = x1[sel], cond_emb[sel], seq_mask[sel]
            len_e = [lengths[i] for i in sel.tolist()]
            eps_e = self._noise_like(x1_e)
            ones_e = torch.ones(n_e, device=dev, dtype=dtype)
            u_e = self._model_forward(
                sample=eps_e, t_end=ones_e, t_start=torch.zeros_like(ones_e),
                encoder_hidden_states=cond_e, lengths=len_e, omega=ones_e * self.inference_omega,
            )
            x_hat, m_e = eps_e - u_e, mask_e.to(dtype)
            if self.endpoint_smooth_sigma:
                from mld.utils.alphaflow_features import valid_frame_gaussian
                x_hat = valid_frame_gaussian(x_hat, len_e, self.endpoint_smooth_sigma, self.endpoint_smooth_channels)
            x_hat = self._project(x_hat, len_e)
            if self.endpoint_loss == "energy":
                # Energy score (strictly proper): two independent draws for the same condition; minimised only when the
                # one-step distribution matches the data given z, so it does not collapse onto the conditional mean.
                eps_e2 = self._noise_like(x1_e)
                u_e2 = self._model_forward(
                    sample=eps_e2, t_end=ones_e, t_start=torch.zeros_like(ones_e),
                    encoder_hidden_states=cond_e, lengths=len_e, omega=ones_e * self.inference_omega,
                )
                x_hat2 = eps_e2 - u_e2
                if self.endpoint_smooth_sigma:
                    x_hat2 = valid_frame_gaussian(x_hat2, len_e, self.endpoint_smooth_sigma, self.endpoint_smooth_channels)
                x_hat2 = self._project(x_hat2, len_e)
                # Same supervised quantities as the MSE endpoint (all features + position temporal differences, each
                # normalised per element), but as a Euclidean distance (beta = 1). Batch-level normalisation only
                # rescales the step (per-sample adaptive weights would break propriety).
                def d(a, b):
                    ef = ((a - b).pow(2) * m_e).sum(dim=(1, 2)) / (m_e.sum(dim=(1, 2)).clamp(min=1) * x1.shape[-1])
                    pa, pb = interhuman_position_residual(a), interhuman_position_residual(b)
                    dd = (pa[:, 1:] - pa[:, :-1]) - (pb[:, 1:] - pb[:, :-1])
                    md = m_e[:, 1:] * m_e[:, :-1]
                    ed = (dd.pow(2) * md).sum(dim=(1, 2)) / (md.sum(dim=(1, 2)).clamp(min=1) * dd.shape[-1])
                    return (ef + ed + 1e-8).sqrt()
                spread = d(x_hat, x_hat2)
                es = 0.5 * (d(x_hat, x1_e) + d(x_hat2, x1_e)) - 0.5 * spread
                alphaflow_loss = alphaflow_loss + self.endpoint_gt_weight * es.mean() / (es.mean().detach() + _c)
                endpoint_gt_feat, endpoint_gt_diff = es.detach().mean(), spread.detach().mean()
        if self.endpoint_gt_weight and self.endpoint_loss == "mse":
            cnt = m_e.sum(dim=(1, 2)).clamp(min=1) * x1.shape[-1]
            err = x_hat - x1_e
            e_feat = (err.pow(2) * m_e).sum(dim=(1, 2)) / cnt          # raw MSE, always logged
            if self.endpoint_feat_loss == "smoothl1":
                sl1 = torch.nn.functional.smooth_l1_loss(x_hat, x1_e, reduction='none', beta=self.smoothl1_beta)
                e_featloss = (sl1 * m_e).sum(dim=(1, 2)) / cnt
                diagnostics["endpoint_sl1_linear_frac"] = (((err.abs() > self.smoothl1_beta).to(dtype) * m_e).sum()
                                                           / cnt.sum()).detach()
                diagnostics["endpoint_sl1"] = e_featloss.detach().mean()
            else:
                e_featloss = e_feat
            p_hat, p_gt = interhuman_position_residual(x_hat), interhuman_position_residual(x1_e)
            d_e = (p_hat[:, 1:] - p_hat[:, :-1]) - (p_gt[:, 1:] - p_gt[:, :-1])
            md = m_e[:, 1:] * m_e[:, :-1]
            e_diff = (d_e.pow(2) * md).sum(dim=(1, 2)) / (md.sum(dim=(1, 2)).clamp(min=1) * d_e.shape[-1])
            e_tot = (e_featloss if self.endpoint_use_feat else 0.0) + (e_diff if self.endpoint_use_diff else 0.0)
            e_term = self.endpoint_gt_weight * (e_tot / (e_tot.detach() + _c)).mean()
            if x_hat.requires_grad:  # gradient magnitude the endpoint term puts on the one-step output (diagnostic only)
                g = torch.autograd.grad(e_term, x_hat, retain_graph=True)[0]
                diagnostics["endpoint_grad_rms"] = ((g.pow(2) * m_e).sum() / cnt.sum()).sqrt().detach()
            alphaflow_loss = alphaflow_loss + e_term
            endpoint_gt_feat, endpoint_gt_diff = e_feat.detach().mean(), e_diff.detach().mean()
            if self.endpoint_bone_weight:
                from mld.utils.alphaflow_features import bone_lengths
                lb = (bone_lengths(x_hat, self.skel_mean, self.skel_std)
                      - bone_lengths(x1_e, self.skel_mean, self.skel_std)) * 100.0     # cm, [n_e, T, 42]
                e_bone = (lb.pow(2) * m_e).sum(dim=(1, 2)) / (m_e.sum(dim=(1, 2)).clamp(min=1) * lb.shape[-1])
                alphaflow_loss = alphaflow_loss + self.endpoint_bone_weight * (e_bone / (e_bone.detach() + _c)).mean()
                diagnostics["endpoint_bone_cm2"] = e_bone.detach().mean()
            if self.endpoint_pv_weight:
                from mld.utils.alphaflow_features import pos_vel_consistency
                e_pv, pv_rms = pos_vel_consistency(x_hat, self.skel_mean, self.skel_std, m_e, self.endpoint_pv_beta_cm)
                alphaflow_loss = alphaflow_loss + self.endpoint_pv_weight * (e_pv / (e_pv.detach() + _c)).mean()
                diagnostics["endpoint_pv_cm"] = pv_rms.detach().mean()
                with torch.no_grad():
                    diagnostics["endpoint_pv_gt_cm"] = pos_vel_consistency(
                        x1_e, self.skel_mean, self.skel_std, m_e, self.endpoint_pv_beta_cm)[1].mean()
        diagnostics["endpoint_gt_feat"] = endpoint_gt_feat
        diagnostics["endpoint_gt_diff"] = endpoint_gt_diff
        if self.uv_dual_head:
            diagnostics["v_head_mse"] = v_head_raw
        diagnostics["lowfreq_raw"] = lowfreq.detach()
        diagnostics["endpoint_count"] = x1.new_tensor(endpoint_count)
        return {
            "diagnostics": diagnostics,
            "model_pred_u":   u_pred,
            "model_pred_v":   None,
            "target_v":       mean_velocity.detach(),
            "alphaflow_loss": alphaflow_loss,
            "v_loss_weight":  0.0,
        }

    @torch.no_grad()
    def reverse_sample(
        self,
        encoder_hidden_states,
        latent_dim,
        num_steps,
        method,
        lengths=None,
        cfg_scale=None,
        use_sde=False,
        omega: Optional[torch.Tensor] = None,
        t_start: Optional[torch.Tensor] = None,
        t_end: Optional[torch.Tensor] = None,
    ):
        """
        1-NFE MeanFlow inference:
            z_1 ~ N(0, noise_scale^2 I), x_0 = z_1 - (t_end - t_start) * u(z_1, t_end, t_start)
        """
        bsz = encoder_hidden_states.shape[0]
        latents = torch.randn(
            (bsz, latent_dim[0], latent_dim[1]*2),
            device=encoder_hidden_states.device,
            dtype=torch.float,
        )
        latents = self._color_time(latents) * self.noise_scale

        t_end = self._expand_condition_scalar(
            value=t_end,
            batch_size=bsz,
            device=latents.device,
            dtype=latents.dtype,
            default=1.0,
        )
        t_start = self._expand_condition_scalar(
            value=t_start,
            batch_size=bsz,
            device=latents.device,
            dtype=latents.dtype,
            default=0.0,
        )
        omega = self._expand_condition_scalar(
            value=(cfg_scale if omega is None and cfg_scale is not None else omega),
            batch_size=bsz,
            device=latents.device,
            dtype=latents.dtype,
            default=self.inference_omega,
        )
        u = self._model_forward(
            sample=latents,
            t_end=t_end,
            t_start=t_start,
            encoder_hidden_states=encoder_hidden_states,
            lengths=lengths,
            omega=omega,
        )
        return latents - pad_v_like_x(t_end - t_start, latents) * u


class DDPMSchedulerWrapper:
    """Wrapper class to make diffusers DDPM/DDIM scheduler compatible with our codebase
    
    Supports four prediction types:
    - epsilon: Predict noise (standard DDPM)
    - sample: Predict x0 directly
    - v_prediction: Predict velocity (Imagen style)
    """
    
    def __init__(self, noise_scheduler, scheduler, denoiser, guidance_scale=1.0, prediction_type="epsilon"):
        """
        Args:
            noise_scheduler: diffusers.DDPMScheduler for training
            scheduler: diffusers.DDIMScheduler for inference
            denoiser: Neural network denoiser
            guidance_scale: CFG scale
            prediction_type: One of ["epsilon", "sample", "v_prediction"]
        """
        self.noise_scheduler = noise_scheduler
        self.scheduler = scheduler
        self.denoiser = denoiser
        self.guidance_scale = guidance_scale
        self.do_cfg = guidance_scale > 1.0
        self.prediction_type = prediction_type
        

        self.noise_scheduler.config.prediction_type = prediction_type
        self.scheduler.config.prediction_type = prediction_type

        
        # Precompute alpha/sigma for compatibility
        self.alphas_cumprod = noise_scheduler.alphas_cumprod
        self.alphas = torch.sqrt(self.alphas_cumprod)
        self.sigmas = torch.sqrt(1 - self.alphas_cumprod)
    
    def add_noise(self, x1, x0=None):
        """Add noise for DDPM training (mimics FlowSampler.add_noise interface)
        
        Args:
            x1: [bs, n_tokens, latent_dim] clean data
            x0: Unused (for interface compatibility)
        
        Returns:
            noisy_latents: Noisy data at timestep t
            target: Training target (depends on prediction_type)
            timesteps: Sampled timesteps
            noise: Initial noise
        """
        latents = x1
        bs = latents.shape[0]
        
        # Sample noise and timesteps
        noise = torch.randn_like(latents)
        timesteps = torch.randint(
            0, 
            self.noise_scheduler.config.num_train_timesteps,
            (bs,),
            device=latents.device
        ).long()
        
        # Add noise
        noisy_latents = self.noise_scheduler.add_noise(latents, noise, timesteps)
        
        # ========== Choose target based on prediction_type ==========
        if self.prediction_type == "sample":
            target = latents  # Predict x0
        elif self.prediction_type == "epsilon":
            target = noise    # Predict noise
        elif self.prediction_type == "v_prediction":
            # Compute velocity target: v = sqrt(alpha_t) * noise - sqrt(1-alpha_t) * x0
            target = self.noise_scheduler.get_velocity(latents, noise, timesteps)
        else:
            raise ValueError(f"Unknown prediction_type: {self.prediction_type}")
        # =============================================================
        
        return noisy_latents, target, timesteps, noise
    
    def predicted_origin(self, model_output, noise_init, noisy_latents, timesteps):
        """Convert model prediction to x0
        
        Args:
            model_output: Model prediction (type depends on prediction_type)
            noise_init: Initial noise (for epsilon prediction)
            noisy_latents: Current noisy sample x_t
            timesteps: Current timesteps
        
        Returns:
            x_0: Predicted clean data
        """
        # ========== Convert based on prediction_type ==========
        if self.prediction_type == "sample":
            # Model directly predicts x0
            return model_output
        
        elif self.prediction_type == "epsilon":
            # Convert noise to x0: x0 = (xt - sqrt(1-alpha_t) * noise) / sqrt(alpha_t)
            alpha_t = self.noise_scheduler.alphas_cumprod[timesteps]
            sqrt_alpha_t = torch.sqrt(alpha_t).view(-1, 1, 1)
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t).view(-1, 1, 1)
            x0 = (noisy_latents - sqrt_one_minus_alpha_t * model_output) / sqrt_alpha_t
            return x0
        
        elif self.prediction_type == "v_prediction":
            # Convert velocity to x0: x0 = sqrt(alpha_t) * xt - sqrt(1-alpha_t) * v
            alpha_t = self.noise_scheduler.alphas_cumprod[timesteps]
            sqrt_alpha_t = torch.sqrt(alpha_t).view(-1, 1, 1)
            sqrt_one_minus_alpha_t = torch.sqrt(1 - alpha_t).view(-1, 1, 1)
            x0 = sqrt_alpha_t * noisy_latents - sqrt_one_minus_alpha_t * model_output
            return x0
        
        else:
            raise ValueError(f"Unknown prediction_type: {self.prediction_type}")
        # =======================================================
    
    def reverse_sample(self, encoder_hidden_states, latent_dim, num_steps=10, 
                      method='ddim', lengths=None, cfg_scale=None, use_sde=False):
        """Reverse sampling using DDIM/DDPM (mimics FlowSampler.reverse_sample)"""
        if cfg_scale is None:
            cfg_scale = self.guidance_scale
        
        do_cfg = cfg_scale > 1.0
        bsz = encoder_hidden_states.shape[0]
        if do_cfg:
            bsz = bsz // 2
        
        # Initialize latents
        latents = torch.randn(
            (bsz, latent_dim[0], latent_dim[1]*2),
            device=encoder_hidden_states.device,
            dtype=torch.float,
        )
        lengths = (torch.cat([torch.tensor(lengths)] * 2) if do_cfg else torch.tensor(lengths))
        
        # Set timesteps
        self.scheduler.set_timesteps(num_steps)
        timesteps = self.scheduler.timesteps.to(encoder_hidden_states.device)
        
        # Scale initial noise
        latents = latents * self.scheduler.init_noise_sigma
        
        # Denoising loop
        for t in timesteps:
            # Expand for CFG
            latent_model_input = torch.cat([latents] * 2) if do_cfg else latents
            latent_model_input = self.scheduler.scale_model_input(latent_model_input, t)
            
            # Predict model output
            model_output = self.denoiser(
                sample=latent_model_input,
                timestep=t,
                timestep_cond=None,
                encoder_hidden_states=encoder_hidden_states,
                lengths=lengths.tolist()
            )[0]
            
            # Perform CFG
            if do_cfg:
                output_uncond, output_text = model_output.chunk(2)
                model_output = output_uncond + cfg_scale * (output_text - output_uncond)
            
            # Compute previous sample
            latents = self.scheduler.step(model_output, t, latents).prev_sample
        
        return latents


""" Flow Model """
class FlowModel(nn.Module):
    def __init__(
            self,
            net,
            schedule: str = "linear",
            sigma_min: float = 0.0
        ):
        """
        Flow Matching, Stochastic Interpolants, or Rectified Flow model. :)
        
        Args:
            net: Neural network that takes in x and t and outputs the vector
                field at that point in time and space with the same shape as x.
            schedule: str, specifies the schedule for the flow. Currently
                supports "linear" and "gvp" (Generalized Variance Path) [3].
            sigma_min: a float representing the standard deviation of the
                Gaussian distribution around the mean of the probability
                path N(t * x1 + (1 - t) * x0, sigma), as used in [1].

        References:
            [1] Lipman et al. (2023). Flow Matching for Generative Modeling.
            [2] Tong et al. (2023). Improving and generalizing flow-based
                generative models with minibatch optimal transport.
            [3] Ma et al. (2024). SiT: Exploring flow and diffusion-based
                generative models with scalable interpolant transformers.
        """
        super().__init__()
        # if isinstance(net_cfg, nn.Module):
        #     self.net = net_cfg
        # else:
        #     self.net = instantiate_from_config(net_cfg)
        self.net = net
        self.sigma_min = sigma_min

        if schedule == "linear":
            self.schedule = LinearSchedule()
        elif schedule == "gvp":
            assert sigma_min == 0.0, "GVP schedule does not support sigma_min."
            self.schedule = GVPSchedule()
        else:
            raise NotImplementedError(f"Schedule {schedule} not implemented.")
        
        self.sde_sampler = FlowSDE(schedule=self.schedule)

    def forward(self, x: Tensor, t: Tensor, cfg_scale=1.0, uc_cond=None, cond_key="y", **kwargs):
        if t.numel() == 1:
            t = t.expand(x.size(0))
        # _pred = self.net(x=x, t=t, **kwargs)
        _pred = forward_with_cfg(x, t, self.net, cfg_scale=cfg_scale, uc_cond=uc_cond, cond_key=cond_key, **kwargs)
        return _pred

    def ode_fn(self, t, x, **kwargs):
        return self(x=x, t=t, **kwargs)


    def generate(self, x: Tensor, sample_kwargs=None, reverse=False, return_intermediates=False, **kwargs):
        """
        Args:
            x: source minibatch (bs, *dim)
            sample_kwargs: dict, additional sampling arguments for the solver
                num_steps: int, number of steps to take
                cfg_scale: float, scale for the classifier-free guidance
                uc_cond: torch.Tensor, unconditional conditioning information (1, *dim) or (bs, *dim)
                cond_key: str, key for the conditional information
                intermediate_freq: int, frequency of intermediate outputs
                use_sde: if true, use SDE sampling instead of ODE
                __ ODE Sampler __:
                    method: str, method for the ODE solver (see torchdiffeq)
                    atol/rtol: float, absolute and relative tolerance for the ODE solver
                __ SDE Sampler __:
                    method: str, method for the SDE solver (euler, heun)
                    diffusion_form: str, form of the diffusion coefficient (sigma, SBDM, ...)
                    diffusion_norm: float, magnitude of the diffusion coefficient (default to 1.0)
                    last_step: str, type of the last step (Mean, Tweedie, Euler)
                    last_step_size: float, size of the last step (default to match the stride of 250 steps over [0,1])
                    progress: bool, whether to show a progress bar
            reverse: bool, whether to reverse the direction of the flow. If True,
                we map from x1 -> x0, otherwise we map from x0 -> x1.
            n_intermediates: int, number of intermediate points to return.
            kwargs: additional arguments for the network (e.g. conditioning information).
        """
        sample_kwargs = sample_kwargs or {}

        # timesteps
        num_steps = sample_kwargs.get("num_steps", 50)
        t = torch.linspace(0, 1, num_steps, dtype=x.dtype).to(x.device)
        t = 1 - t if reverse else t

        # include classifier-free guidance
        cfg_kwargs = dict(
            cfg_scale=sample_kwargs.get("cfg_scale", 1.0),
            uc_cond=sample_kwargs.get("uc_cond", None),
            cond_key=sample_kwargs.get("cond_key", "y"),
        )

        # SDE sampling
        if sample_kwargs.get("use_sde", False):
            results = self.sde_sampler.sample(
                init=x,
                model=self.net,                         # sde_sampler already includes CFG
                sampling_method=sample_kwargs.get("method", "euler"),
                diffusion_form=sample_kwargs.get("diffusion_form", "sigma"),
                diffusion_norm=sample_kwargs.get("diffusion_norm", 1.0),
                last_step=sample_kwargs.get("last_step", "Mean"),
                last_step_size=sample_kwargs.get("last_step_size", 0.04),
                num_steps=num_steps,
                progress=sample_kwargs.get("progress", False),
                return_intermediates=True,
                **cfg_kwargs,
                **kwargs
            )

        # ODE sampling
        else:
            ode_fn = partial(self.ode_fn, **kwargs, **cfg_kwargs)
            results = odeint(
                ode_fn,
                x,
                t,
                method=sample_kwargs.get("method", "euler"),
                atol=sample_kwargs.get("atol", _ATOL),
                rtol=sample_kwargs.get("rtol", _RTOL)
            )

        if return_intermediates:
            intermediate_freq = sample_kwargs.get("intermediate_freq", 5)
            results = torch.stack([results[0], *results[1:-1:intermediate_freq], results[-1]], 0)
            return results
        return results[-1]

    """ Training """

    def compute_xt(self, x0: Tensor, x1: Tensor, t: Tensor):
        """
        Sample from the time-dependent density p_t
            xt ~ N(alpha_t * x1 + sigma_t * x0, sigma_min * I),
        according to Eq. (1) in [3] and for the linear schedule Eq. (14) in [2].

        Args:
            x0 : shape (bs, *dim), represents the source minibatch (noise)
            x1 : shape (bs, *dim), represents the target minibatch (data)
            t  : shape (bs,) represents the time in [0, 1]
        Returns:
            xt : shape (bs, *dim), sampled point along the time-dependent density p_t
        """
        t = pad_v_like_x(t, x0)
        alpha_t = self.schedule.alpha_t(t)
        sigma_t = self.schedule.sigma_t(t)
        xt = alpha_t * x1 + sigma_t * x0
        if self.sigma_min > 0:
            xt += self.sigma_min * torch.randn_like(xt)
        return xt

    def compute_ut(self, x0: Tensor, x1: Tensor, t: Tensor):
        """
        Compute the time-dependent conditional vector field
            ut = alpha_dt_t * x1 + sigma_dt_t * x0,
        see Eq. (7) in [3].

        Args:
            x0 : Tensor, shape (bs, *dim), represents the source minibatch (noise)
            x1 : Tensor, shape (bs, *dim), represents the target minibatch (data)
            t  : FloatTensor, shape (bs,) represents the time in [0, 1]
        Returns:
            ut : conditional vector field
        """
        t = pad_v_like_x(t, x0)
        alpha_dt_t = self.schedule.alpha_dt_t(t)
        sigma_dt_t = self.schedule.sigma_dt_t(t)
        return alpha_dt_t * x1 + sigma_dt_t * x0

    def training_losses(self, x1: Tensor, x0: Tensor = None, **cond_kwargs):
        """
        Args:
            x1: shape (bs, *dim), represents the target minibatch (data)
            x0: shape (bs, *dim), represents the source minibatch, if None
                we sample x0 from a standard normal distribution.
            cond_kwargs: additional arguments for the conditional flow
                network (e.g. conditioning information)
        Returns:
            loss: scalar, the training loss for the flow model
        """
        if x0 is None:
            x0 = torch.randn_like(x1)

        bs, dev, dtype = x1.shape[0], x1.device, x1.dtype

        # Sample time t from uniform distribution U(0, 1)
        t = torch.rand(bs, device=dev, dtype=dtype)

        # sample xt and ut
        xt = self.compute_xt(x0=x0, x1=x1, t=t)
        ut = self.compute_ut(x0=x0, x1=x1, t=t)
        vt = self.forward(x=xt, t=t, **cond_kwargs)

        return (vt - ut).square().mean()
