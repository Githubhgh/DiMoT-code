"""Opt-in AlphaFlow v2 coordinates and regularizer; no dataset or asset I/O."""
import math
import torch


def motion_mask(lengths, motion):
    lengths = torch.as_tensor(lengths, device=motion.device)
    if lengths.ndim != 1 or len(lengths) != len(motion):
        raise ValueError("One valid length is required per motion")
    if not ((lengths >= 1) & (lengths <= motion.shape[1]) & (lengths == lengths.long())).all():
        raise ValueError("Lengths must be integers within the motion time axis")
    return (torch.arange(motion.shape[1], device=motion.device)[None] < lengths[:, None])[..., None]


@torch.no_grad()
def frozen_anchor(vae_helper, z, lengths):
    vae = vae_helper.vae
    if any(p.requires_grad for p in vae.parameters()):
        raise RuntimeError("Residual anchor requires the original frozen VAE")
    vae.eval()
    anchor = vae_helper.decode_motion(z.detach(), lengths)
    return anchor * motion_mask(lengths, anchor)


def target_coordinates(motion, anchor, lengths):
    if anchor is None:
        return motion  # Preserve the legacy full-feature path exactly.
    if motion.shape != anchor.shape:
        raise ValueError("Anchor and target must share normalized feature coordinates")
    return (motion - anchor.detach()) * motion_mask(lengths, motion)


def motion_coordinates(prediction, anchor, lengths):
    if anchor is None:
        return prediction
    if prediction.shape != anchor.shape:
        raise ValueError("Anchor and prediction shape mismatch")
    return (prediction + anchor.detach()) * motion_mask(lengths, prediction)


def valid_frame_gaussian(features, lengths, sigma=1.0, channels="all"):
    """Differentiable temporal Gaussian, nearest edges, excluding padded frames.

    channels="position": only the two people's 22*3 normalized XYZ channels (0:66, 262:328) are filtered,
    every other channel is returned unchanged.
    """
    if not math.isfinite(sigma) or sigma < 0:
        raise ValueError("Gaussian sigma must be finite and nonnegative")
    if channels not in {"all", "position"}:
        raise ValueError("channels must be 'all' or 'position'")
    motion_mask(lengths, features)
    if sigma == 0:
        return features
    radius = int(4.0 * sigma + 0.5)
    offsets = torch.arange(-radius, radius + 1, device=features.device, dtype=features.dtype)
    kernel = torch.exp(-0.5 * (offsets / sigma).square())
    kernel = (kernel / kernel.sum()).reshape(1, 1, -1)
    result = torch.zeros_like(features)
    for i, length in enumerate(lengths):
        length = int(length)
        signal = features[i, :length].transpose(0, 1).unsqueeze(1)
        signal = torch.nn.functional.pad(signal, (radius, radius), mode='replicate')
        smoothed = torch.nn.functional.conv1d(signal, kernel)
        result[i, :length] = smoothed.squeeze(1).transpose(0, 1)
    if channels == "position":
        if features.shape[-1] != 524:
            raise ValueError("position-only smoothing requires the dual-person 524-feature representation")
        keep = torch.ones(524, dtype=torch.bool, device=features.device)
        keep[:66] = False; keep[262:328] = False
        result = torch.where(keep, features * motion_mask(lengths, features), result)
    return result


def interhuman_position_residual(residual):
    """Normalized XYZ channels established by InterHumanDataModule.feats2joints.

    Two 262-feature people, each beginning with 22*3 global joint coordinates.
    Rotations, velocities and contact channels are excluded from G7.
    """
    if residual.shape[-1] != 524:
        raise ValueError("G7 requires the established dual-person 524-feature representation")
    return torch.cat((residual[..., :66], residual[..., 262:328]), dim=-1)


def low_frequency_energy(residual, lengths, fraction=0.1):
    """Orthonormal DCT-II DC + ceil(fraction*(L-1)) lowest non-DC bins.

    Parseval energy of the temporal lowpass / total valid feature elements.
    The caller selects the feature channels; this function preserves them.
    Padding contributes neither coefficients nor denominator.
    """
    if not math.isfinite(fraction) or not 0 < fraction <= 1:
        raise ValueError("Low-frequency fraction must be in (0, 1]")
    motion_mask(lengths, residual)
    energy = residual.new_zeros((), dtype=torch.float32)
    count = 0
    for item, length in zip(residual, lengths):
        length = int(length)
        bins = 1 + math.ceil(fraction * (length - 1))
        t = torch.arange(length, device=item.device, dtype=torch.float32) + 0.5
        k = torch.arange(bins, device=item.device, dtype=torch.float32)
        basis = torch.cos(math.pi / length * k[:, None] * t[None]) * math.sqrt(2 / length)
        basis[0] *= 1 / math.sqrt(2)
        coefficients = basis @ item[:length].float()
        energy = energy + coefficients.square().sum()
        count += length * item.shape[-1]
    return energy / count


SMPL22_PARENTS = (-1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9, 9, 12, 13, 14, 16, 17, 18, 19)


def skeleton_project(features, lengths, mean, std, eps=1e-6):
    """Skeleton-consistent projection of the two people's joint positions (2026-11-14, user).

    features: normalized dual-person features [B, T, 524]; mean/std: per-person 262-d normalizer statistics.
    For each person and clip, every bone gets ONE length = its mean length over the valid frames; positions are
    rebuilt from the root along the SMPL-22 tree keeping each bone's direction. Root, velocities, rotations and
    contacts are unchanged; padded frames are returned unchanged. Differentiable (gradients reach directions and lengths).
    """
    if features.shape[-1] != 524:
        raise ValueError("skeleton_project expects the dual-person 524-feature representation")
    B, T, _ = features.shape
    valid = motion_mask(lengths, features).to(features.dtype)            # [B, T, 1]
    mean = torch.as_tensor(mean, device=features.device, dtype=features.dtype)[:66]
    std = torch.as_tensor(std, device=features.device, dtype=features.dtype)[:66]
    par = torch.tensor(SMPL22_PARENTS[1:], device=features.device)
    out = features.clone()
    for a in (0, 262):
        p = (features[..., a:a + 66] * std + mean).reshape(B, T, 22, 3)
        bone = p[:, :, 1:] - p[:, :, par]                                 # [B, T, 21, 3]
        ln = bone.norm(dim=-1).clamp_min(eps)                             # [B, T, 21]
        clip_len = (ln * valid).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp_min(1)
        unit = bone / ln.unsqueeze(-1)
        joints = [p[:, :, 0]]
        for j in range(1, 22):
            joints.append(joints[SMPL22_PARENTS[j]] + clip_len[:, :, j - 1, None] * unit[:, :, j - 1])
        q = (torch.stack(joints, 2).reshape(B, T, 66) - mean) / std
        out[..., a:a + 66] = torch.where(valid.bool(), q, features[..., a:a + 66])
    return out


def bone_lengths(features, mean, std):
    """Per-frame SMPL-22 bone lengths of both people (2026-11-14, endpoint bone-length term). Returns [B, T, 42] in
    the dataset's position unit (metres); differentiable."""
    if features.shape[-1] != 524:
        raise ValueError("bone_lengths expects the dual-person 524-feature representation")
    B, T, _ = features.shape
    mean = torch.as_tensor(mean, device=features.device, dtype=features.dtype)[:66]
    std = torch.as_tensor(std, device=features.device, dtype=features.dtype)[:66]
    par = torch.tensor(SMPL22_PARENTS[1:], device=features.device)
    out = []
    for a in (0, 262):
        p = (features[..., a:a + 66] * std + mean).reshape(B, T, 22, 3)
        out.append((p[:, :, 1:] - p[:, :, par]).norm(dim=-1))
    return torch.cat(out, -1)


def pos_vel_consistency(features, mean, std, mask, beta_cm=1.0):
    """2026-11-16 (user, P1): position-velocity consistency of a (predicted) dual-person motion.

    InterHuman features per person: [0:66] global joint positions, [66:132] joint velocities with
    vel[t] = pos[t+1] - pos[t] in the same global frame and unit (metres) - see mld/data/utils.py process_motion_np
    and rigid_transform (both rotate positions and velocities; the translation only shifts positions). For every
    frame pair (t, t+1) inside the valid length the residual is d[t] = (pos[t+1] - pos[t]) - vel[t] (cm).
    The last valid frame has no partner (its velocity points past the clip) and is excluded.
    features: normalised [B, T, 524]; mask: [B, T, 1] valid-frame mask. Returns (per-sample SmoothL1 of d with
    beta in cm, per-sample RMS of d in cm); both differentiable w.r.t. features. GT data gives d = 0 up to float error.
    """
    if features.shape[-1] != 524:
        raise ValueError("pos_vel_consistency expects the dual-person 524-feature representation")
    mean = torch.as_tensor(mean, device=features.device, dtype=features.dtype)[:132]
    std = torch.as_tensor(std, device=features.device, dtype=features.dtype)[:132]
    d = []
    for a in (0, 262):
        x = features[..., a:a + 132] * std + mean
        pos, vel = x[..., :66], x[..., 66:132]
        d.append(((pos[:, 1:] - pos[:, :-1]) - vel[:, :-1]) * 100.0)
    d = torch.cat(d, -1)                                         # [B, T-1, 132] cm
    m = (mask[:, 1:] * mask[:, :-1]).to(features.dtype)          # both frames valid
    cnt = m.sum(dim=(1, 2)).clamp(min=1) * d.shape[-1]
    sl1 = torch.nn.functional.smooth_l1_loss(d, torch.zeros_like(d), reduction='none', beta=float(beta_cm))
    return (sl1 * m).sum(dim=(1, 2)) / cnt, ((d.pow(2) * m).sum(dim=(1, 2)) / cnt).sqrt()
