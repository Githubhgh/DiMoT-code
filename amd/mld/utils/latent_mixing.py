"""Online latent conditioning augmentation for the existing DisCoRD training path."""
import math
import torch


def mix_generated_latents(model, encoded, texts, lengths, probability, seed, step):
    probability = float(probability)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("GENERATED_LATENT_PROB must be finite and within [0, 1]")
    if len(texts) != len(encoded) or len(lengths) != len(encoded):
        raise ValueError("Latents, texts and lengths must have the same batch size")
    model._last_mix_indices = []  # 2026-11-14: which batch rows carry a GENERATED (unpaired) z
    if probability == 0:
        return encoded, 0
    if not hasattr(model, "latent_sampler"):
        raise ValueError("Online latent mixing requires the pretrained latent sampler")

    # A separate stream preserves the training noise, dropout and FM/MF draws.
    mix_seed = (int(seed) + 1000003 * (int(step) + 1)) % (2**63 - 1)
    generator = torch.Generator(device="cpu").manual_seed(mix_seed)
    indices = (torch.rand(len(encoded), generator=generator) < probability).nonzero().flatten().tolist()
    if not indices:
        return encoded, 0
    selected_texts = [texts[i] for i in indices]
    selected_lengths = [int(lengths[i]) for i in indices]
    modules = list(dict.fromkeys(
        list(model.latent_denoiser.modules()) + list(model.text_encoder_frozen.modules())
    ))
    modes = [(module, module.training) for module in modules]
    if any(p.requires_grad for root in (model.latent_denoiser, model.text_encoder_frozen)
           for p in root.parameters()):
        raise RuntimeError("Latent generator and its text encoder must be frozen")
    devices = [encoded.device.index] if encoded.is_cuda else []
    try:
        model.latent_denoiser.eval()
        model.text_encoder_frozen.eval()
        with torch.no_grad(), torch.random.fork_rng(devices=devices):
            torch.random.default_generator.manual_seed(mix_seed + 1)
            if encoded.is_cuda:
                with torch.cuda.device(encoded.device):
                    torch.cuda.manual_seed(mix_seed + 1)
            tokens = ([""] * len(indices) + selected_texts
                      if model.guidance_scale > 1 else selected_texts)
            text_emb = model.text_encoder_frozen(tokens)
            generated = model.latent_sampler.reverse_sample(
                encoder_hidden_states=text_emb,
                latent_dim=tuple(encoded.shape[1:]),
                num_steps=model.num_steps,
                method=model.flow_method,
                cfg_scale=model.guidance_scale,
                lengths=selected_lengths,
            )
            expected = (len(indices), *encoded.shape[1:])
            if tuple(generated.shape) != expected or not torch.isfinite(generated).all():
                raise RuntimeError(f"Invalid generated latents: {tuple(generated.shape)}, expected {expected}")
            mixed = encoded.clone()
            mixed[indices] = generated.to(encoded)
            model._last_mix_indices = list(indices)
            return mixed, len(indices)
    finally:
        # The frozen text encoder is shared with the existing training path.
        for module, training in modes:
            module.training = training


def paired_latent_jitter(encoded, channel_std, probability, amplitude, seed, step, rank=0):
    """Perturb each example's own stochastic E(x), preserving the target and global RNG.

    channel_std is training-only calibrated over batch/token axes; no fallback.
    The caller owns calibration provenance and passes its immutable values.
    """
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("PAIRED_JITTER_PROB must be within [0, 1]")
    if not math.isfinite(amplitude) or amplitude < 0:
        raise ValueError("PAIRED_JITTER_AMPLITUDE must be finite and nonnegative")
    if probability == 0 or amplitude == 0:
        return encoded, {"count": 0, "delta_rms": encoded.new_zeros(())}
    if channel_std is None:
        raise ValueError("Training-calibrated per-channel latent std required")
    std = torch.as_tensor(channel_std, dtype=encoded.dtype, device=encoded.device)
    if std.shape != (encoded.shape[-1],) or not torch.isfinite(std).all() or (std < 0).any():
        raise ValueError("Training-calibrated nonnegative per-channel latent std required")
    jitter_seed = (int(seed) + 32452843 + 49979687 * (int(step) + 1) + 67867967 * int(rank)) % (2**63 - 1)
    generator = torch.Generator(device="cpu").manual_seed(jitter_seed)
    selected = torch.rand(len(encoded), generator=generator) < probability
    delta = torch.randn(encoded.shape, generator=generator, dtype=torch.float32).to(encoded)
    delta = delta * std * amplitude * selected.to(encoded.device)[:, None, None]
    return encoded + delta, {"count": int(selected.sum()), "delta_rms": delta.square().mean().sqrt().detach()}


def sdedit_paired_latents(model, encoded, texts, lengths, probability, t0, num_steps, seed, step):
    """2026-11-20 (user: fine-tune AMD on S1-style z). SDEdit-paired latents: for a random subset of rows, push the row's OWN z = E(x)
    to flow time t0 (0 = noise, 1 = data; t0 = 0.7 -> 30 % noise) with the frozen latent flow's schedule, then integrate the frozen
    latent flow (S1 e499: text + frame-count condition, latent CFG = model.guidance_scale, solver = model.flow_method) from t0 to 1.
    The result keeps the row's choreography/length, so the row stays PAIRED with its GT motion (endpoint GT, paired jitter and every
    loss unchanged; _last_mix_indices untouched). Separate RNG stream: training noise / dropout / jitter draws are unaffected."""
    probability, t0 = float(probability), float(t0)
    if not math.isfinite(probability) or not 0 <= probability <= 1:
        raise ValueError("SDEDIT_PROB must be finite and within [0, 1]")
    if not 0 < t0 < 1:
        raise ValueError("SDEDIT_T0 must be within (0, 1)")
    if probability == 0:
        return encoded, 0
    if not hasattr(model, "latent_sampler"):
        raise ValueError("SDEdit latents require the pretrained latent sampler")
    sd_seed = (int(seed) + 7777771 + 1000003 * (int(step) + 1)) % (2**63 - 1)
    generator = torch.Generator(device="cpu").manual_seed(sd_seed)
    indices = (torch.rand(len(encoded), generator=generator) < probability).nonzero().flatten().tolist()
    if not indices:
        return encoded, 0
    modules = list(dict.fromkeys(list(model.latent_denoiser.modules()) + list(model.text_encoder_frozen.modules())))
    modes = [(module, module.training) for module in modules]
    if any(p.requires_grad for root in (model.latent_denoiser, model.text_encoder_frozen) for p in root.parameters()):
        raise RuntimeError("Latent generator and its text encoder must be frozen")
    from torchdiffeq import odeint
    try:
        model.latent_denoiser.eval(); model.text_encoder_frozen.eval()
        with torch.no_grad():
            z = encoded[indices].float()
            noise = torch.randn(z.shape, generator=generator, dtype=torch.float32).to(z.device)
            tt = torch.full((len(indices),), t0, device=z.device, dtype=z.dtype)
            x = model.latent_flow_scheduler.compute_xt(x0=noise, x1=z, t=tt)
            sel_texts = [texts[i] for i in indices]; sel_len = [int(lengths[i]) + 1 for i in indices]  # 2026-11-20 (Astra): frame count = L+1, as the latent flow was trained and is sampled
            cfg = model.guidance_scale
            emb = model.text_encoder_frozen([""] * len(indices) + sel_texts if cfg > 1 else sel_texts)
            ts = torch.linspace(t0, 1, int(num_steps), dtype=x.dtype, device=x.device)
            out = odeint(lambda t, y: model.latent_sampler.ode_fn(y, t, emb, cfg, sel_len), x, ts, method=model.flow_method, atol=1e-6, rtol=1e-3)[-1]
            if tuple(out.shape) != tuple(z.shape) or not torch.isfinite(out).all():
                raise RuntimeError(f"Invalid SDEdit latents {tuple(out.shape)}")
            mixed = encoded.clone(); mixed[indices] = out.to(encoded)
            return mixed, len(indices)
    finally:
        for module, training in modes:
            module.training = training
