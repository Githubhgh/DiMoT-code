"""Motion evaluation metrics for InterHuman dataset.

This module provides a unified MotionMetrics class that consolidates all metrics
for evaluating motion generation quality, including:
  - APE (Average Position Error) and AVE (Average Velocity Error)
  - Motion Reconstruction (MR) metrics: MPJPE, PAMPJPE, ACCEL
  - Text-to-Motion (TM2T) metrics: Matching, R-precision, FID, Diversity
  - Multi-Modality (MM) metrics
  - Unconditional (Uncond) metrics: FID, KID, Diversity
  - InterHuman-specific geometric metrics

Follows Google Python Style Guide:
https://google.github.io/styleguide/pyguide.html
"""

import os
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch import Tensor
from torchmetrics import Metric

from mld.data.utils import lengths_to_mask
from mld.data.loss_utils import GeometricLoss, InterLoss
from mld.models.model_utils import remove_padding
from mld.utils.quaternion import qbetween, qinv, qmul





"""Utility functions for motion metrics computation.

This module provides helper functions for computing various motion evaluation
metrics, including distance calculations, statistical measures, and metric-specific
computations.

Follows Google Python Style Guide:
https://google.github.io/styleguide/pyguide.html
"""

import sys

import numpy as np
import scipy.linalg
import torch
from torch import linalg

# Embedding scale factor for normalization
EMB_SCALE = 6


def l2_norm(x1: torch.Tensor, x2: torch.Tensor, dim: int) -> torch.Tensor:
    """Compute L2 norm between two tensors.
    
    Args:
        x1: First tensor.
        x2: Second tensor.
        dim: Dimension along which to compute the norm.
    
    Returns:
        L2 norm between x1 and x2.
    """
    return torch.linalg.vector_norm(x1 - x2, ord=2, dim=dim)


def variance(x: torch.Tensor, T: int, dim: int) -> torch.Tensor:
    """Compute variance along specified dimension.
    
    Args:
        x: Input tensor.
        T: Number of time steps.
        dim: Dimension along which to compute variance.
    
    Returns:
        Variance of x along the specified dimension.
    """
    mean = x.mean(dim)
    out = (x - mean) ** 2
    out = out.sum(dim)
    return out / (T - 1)


def sqrtm(input_matrix: torch.Tensor) -> torch.Tensor:
    """Compute matrix square root.
    
    Args:
        input_matrix: Input square matrix.
    
    Returns:
        Square root of the input matrix.
    """
    m = input_matrix.detach().cpu().numpy().astype(np.float64_)
    sqrtm_result = torch.from_numpy(scipy.linalg.sqrtm(m)).to(input_matrix)
    return sqrtm_result


def euclidean_distance_matrix(matrix1: torch.Tensor, matrix2: torch.Tensor) -> torch.Tensor:
    """Compute pairwise Euclidean distance matrix between two sets of vectors.
    
    Args:
        matrix1: First matrix of shape [N1, D].
        matrix2: Second matrix of shape [N2, D].
    
    Returns:
        Distance matrix of shape [N1, N2] where dist[i, j] = ||matrix1[i] - matrix2[j]||.
    """
    assert matrix1.shape[1] == matrix2.shape[1], "Matrices must have same feature dimension"
    d1 = -2 * torch.mm(matrix1, matrix2.T)
    d2 = torch.sum(torch.square(matrix1), axis=1, keepdims=True)
    d3 = torch.sum(torch.square(matrix2), axis=1)
    dists = torch.sqrt(d1 + d2 + d3)
    return dists


def euclidean_distance_matrix_np(matrix1: np.ndarray, matrix2: np.ndarray) -> np.ndarray:
    """Compute pairwise Euclidean distance matrix (NumPy version).
    
    Args:
        matrix1: First matrix of shape [N1, D].
        matrix2: Second matrix of shape [N2, D].
    
    Returns:
        Distance matrix of shape [N1, N2].
    """
    assert matrix1.shape[1] == matrix2.shape[1], "Matrices must have same feature dimension"
    d1 = -2 * np.dot(matrix1, matrix2.T)
    d2 = np.sum(np.square(matrix1), axis=1, keepdims=True)
    d3 = np.sum(np.square(matrix2), axis=1)
    dists = np.sqrt(d1 + d2 + d3)
    return dists


def calculate_top_k(mat: torch.Tensor, top_k: int) -> torch.Tensor:
    """Calculate top-k accuracy matrix.
    
    Args:
        mat: Matrix of sorted indices.
        top_k: Number of top predictions to consider.
    
    Returns:
        Boolean matrix indicating whether correct prediction is in top-k.
    """
    size = mat.shape[0]
    gt_mat = (torch.unsqueeze(torch.arange(size), 1)
              .to(mat.device)
              .repeat_interleave(size, 1))
    bool_mat = mat == gt_mat
    correct_vec = False
    top_k_list = []
    for i in range(top_k):
        correct_vec = correct_vec | bool_mat[:, i]
        top_k_list.append(correct_vec[:, None])
    top_k_mat = torch.cat(top_k_list, dim=1)
    return top_k_mat


def calculate_activation_statistics(activations: torch.Tensor) -> tuple:
    """Calculate mean and covariance of activation features.
    
    Args:
        activations: Activation tensor of shape [num_samples, dim_feat].
    
    Returns:
        Tuple of (mean, covariance) where mean has shape [dim_feat] and
        covariance has shape [dim_feat, dim_feat].
    """
    activations = activations.cpu().numpy() * EMB_SCALE
    mu = np.mean(activations, axis=0)
    sigma = np.cov(activations, rowvar=False)
    return mu, sigma


def calculate_activation_statistics_np(activations: np.ndarray) -> tuple:
    """Calculate mean and covariance of activation features (NumPy version).
    
    Args:
        activations: Activation array of shape [num_samples, dim_feat].
    
    Returns:
        Tuple of (mean, covariance).
    """
    activations = activations * EMB_SCALE
    mu = np.mean(activations, axis=0)
    cov = np.cov(activations, rowvar=False)
    return mu, cov



def calculate_frechet_distance_np(
    mu1: np.ndarray,
    sigma1: np.ndarray,
    mu2: np.ndarray,
    sigma2: np.ndarray,
    eps: float = 1e-6
) -> float:
    """Calculate Fréchet Distance between two multivariate Gaussians.
    
    The Fréchet distance between two multivariate Gaussians X_1 ~ N(mu_1, C_1)
    and X_2 ~ N(mu_2, C_2) is:
        d^2 = ||mu_1 - mu_2||^2 + Tr(C_1 + C_2 - 2*sqrt(C_1*C_2))
    
    Stable version by Dougal J. Sutherland.
    
    Args:
        mu1: Mean of first distribution.
        mu2: Mean of second distribution.
        sigma1: Covariance matrix of first distribution.
        sigma2: Covariance matrix of second distribution.
        eps: Small value to add to diagonal if product is singular.
    
    Returns:
        Fréchet distance between the two distributions.
    """
    mu1 = np.atleast_1d(mu1)
    mu2 = np.atleast_1d(mu2)
    sigma1 = np.atleast_2d(sigma1)
    sigma2 = np.atleast_2d(sigma2)

    assert mu1.shape == mu2.shape, "Mean vectors have different lengths"
    assert sigma1.shape == sigma2.shape, "Covariance matrices have different dimensions"

    diff = mu1 - mu2
    
    # Compute matrix square root of product
    covmean, _ = scipy.linalg.sqrtm(sigma1.dot(sigma2), disp=False)
    if not np.isfinite(covmean).all():
        msg = f"FID calculation produces singular product; adding {eps} to diagonal"
        print(msg)
        offset = np.eye(sigma1.shape[0]) * eps
        covmean = scipy.linalg.sqrtm((sigma1 + offset).dot(sigma2 + offset))

    # Handle numerical errors that give imaginary components
    if np.iscomplexobj(covmean):
        if not np.allclose(np.diagonal(covmean).imag, 0, atol=1e-3):
            m = np.max(np.abs(covmean.imag))
            raise ValueError(f"Imaginary component {m}")
        covmean = covmean.real
    
    tr_covmean = np.trace(covmean)
    return diff.dot(diff) + np.trace(sigma1) + np.trace(sigma2) - 2 * tr_covmean


def calculate_diversity(activation: torch.Tensor, diversity_times: int) -> float:
    """Calculate diversity metric for motion generation.
    
    Args:
        activation: Activation features of shape [num_samples, dim_feat].
        diversity_times: Number of sample pairs to use for diversity calculation.
    
    Returns:
        Mean pairwise distance between randomly sampled pairs.
    """
    assert len(activation.shape) == 2
    assert activation.shape[0] > diversity_times
    num_samples = activation.shape[0]
    activation = activation * EMB_SCALE

    first_indices = np.random.choice(num_samples, diversity_times, replace=False)
    second_indices = np.random.choice(num_samples, diversity_times, replace=False)
    dist = linalg.norm(activation[first_indices] - activation[second_indices], axis=1)
    return dist.mean()


def calculate_diversity_np(activation: np.ndarray, diversity_times: int) -> float:
    """Calculate diversity metric (NumPy version).
    
    Args:
        activation: Activation features of shape [num_samples, dim_feat].
        diversity_times: Number of sample pairs to use.
    
    Returns:
        Mean pairwise distance between randomly sampled pairs.
    """
    assert len(activation.shape) == 2
    assert activation.shape[0] > diversity_times
    num_samples = activation.shape[0]

    activation = activation * EMB_SCALE
    first_indices = np.random.choice(num_samples, diversity_times, replace=False)
    second_indices = np.random.choice(num_samples, diversity_times, replace=False)
    dist = scipy.linalg.norm(
        (activation[first_indices] - activation[second_indices]) / 2, axis=1
    )
    return dist.mean()


def calculate_multimodality_np(activation: np.ndarray, multimodality_times: int) -> float:
    """Calculate multi-modality metric.
    
    Args:
        activation: Activation features of shape [num_sentences, num_samples, dim_feat].
        multimodality_times: Number of sample pairs per sentence.
    
    Returns:
        Mean pairwise distance within each sentence.
    """
    assert len(activation.shape) == 3
    assert activation.shape[1] > multimodality_times
    num_per_sent = activation.shape[1]

    first_dices = np.random.choice(num_per_sent, multimodality_times, replace=False)
    second_dices = np.random.choice(num_per_sent, multimodality_times, replace=False)
    dist = scipy.linalg.norm(
        activation[:, first_dices] - activation[:, second_dices], axis=2
    )
    return dist.mean()


# motion reconstructions metrics


def batch_compute_similarity_transform_torch(
    S1: torch.Tensor, S2: torch.Tensor
) -> tuple:
    """Compute similarity transform (sR, t) between two sets of 3D points.
    
    Solves the orthogonal Procrustes problem to find the optimal similarity
    transform that maps S1 to S2.
    
    Args:
        S1: First set of 3D points, shape [batch, joints, 3] or [batch, 3, joints].
        S2: Second set of 3D points, same shape as S1.
    
    Returns:
        Tuple of (S1_hat, (scale, R, t)) where:
            - S1_hat: Transformed S1, same shape as input
            - scale: Scale factor
            - R: Rotation matrix [batch, 3, 3]
            - t: Translation vector [batch, 3, 1]
    """
    transposed = False
    if S1.shape[0] != 3 and S1.shape[0] != 2:
        S1 = S1.permute(0, 2, 1)
        S2 = S2.permute(0, 2, 1)
        transposed = True
    assert S2.shape[1] == S1.shape[1]

    # Remove mean
    mu1 = S1.mean(axis=-1, keepdims=True)
    mu2 = S2.mean(axis=-1, keepdims=True)
    X1 = S1 - mu1
    X2 = S2 - mu2

    # Compute variance of X1 for scale
    var1 = torch.sum(X1**2, dim=1).sum(dim=1)

    # Outer product of X1 and X2
    K = X1.bmm(X2.permute(0, 2, 1))

    # SVD to find rotation
    U, s, V = torch.svd(K)

    # Fix orientation to get det(R)=1
    Z = torch.eye(U.shape[1], device=S1.device).unsqueeze(0)
    Z = Z.repeat(U.shape[0], 1, 1)
    Z[:, -1, -1] *= torch.sign(torch.det(U.bmm(V.permute(0, 2, 1))))

    # Construct rotation matrix
    R = V.bmm(Z.bmm(U.permute(0, 2, 1)))

    # Recover scale
    scale = torch.cat([torch.trace(x).unsqueeze(0) for x in R.bmm(K)]) / var1

    # Recover translation
    t = mu2 - (scale.unsqueeze(-1).unsqueeze(-1) * (R.bmm(mu1)))

    # Apply transform
    S1_hat = scale.unsqueeze(-1).unsqueeze(-1) * R.bmm(S1) + t

    if transposed:
        S1_hat = S1_hat.permute(0, 2, 1)

    return S1_hat, (scale, R, t)


def compute_mpjpe(
    preds: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor = None,
    pck_joints: list = None,
    sample_wise: bool = True
) -> torch.Tensor:
    """Compute Mean Per-Joint Position Error (MPJPE).
    
    Often referred to as "Protocol #1" in many papers.
    
    Args:
        preds: Predicted joint positions [batch, joints, 3].
        target: Target joint positions [batch, joints, 3].
        valid_mask: Boolean mask for valid joints [batch, joints].
        pck_joints: Specific joints to compute PCK for.
        sample_wise: Whether to compute per-sample metrics.
    
    Returns:
        MPJPE values per sample or per joint.
    """
    assert preds.shape == target.shape, f"Shape mismatch: {preds.shape} vs {target.shape}"
    mpjpe = torch.norm(preds - target, p=2, dim=-1)

    if pck_joints is None:
        if sample_wise:
            mpjpe_seq = (
                (mpjpe * valid_mask.float()).sum(-1) / valid_mask.float().sum(-1)
                if valid_mask is not None
                else mpjpe.mean(-1)
            )
        else:
            mpjpe_seq = mpjpe[valid_mask] if valid_mask is not None else mpjpe
        return mpjpe_seq
    else:
        mpjpe_pck_seq = mpjpe[:, pck_joints]
        return mpjpe_pck_seq


def align_by_parts(joints: torch.Tensor, align_inds: list = None) -> torch.Tensor:
    """Align joints by centering specified indices (e.g., pelvis).
    
    Args:
        joints: Joint positions [batch, joints, 3].
        align_inds: Indices of joints to use for centering.
    
    Returns:
        Centered joint positions.
    """
    if align_inds is None:
        return joints
    pelvis = joints[:, align_inds].mean(1)
    return joints - torch.unsqueeze(pelvis, dim=1)


def calc_mpjpe(
    preds: torch.Tensor,
    target: torch.Tensor,
    align_inds: list = [0],
    sample_wise: bool = True,
    trans: torch.Tensor = None
) -> torch.Tensor:
    """Calculate MPJPE with optional alignment.
    
    Args:
        preds: Predicted joint positions [batch, joints, 3].
        target: Target joint positions [batch, joints, 3].
        align_inds: Indices to use for root alignment.
        sample_wise: Whether to return per-sample metrics.
        trans: Optional translation to apply after alignment.
    
    Returns:
        MPJPE for each sample or joint.
    """
    valid_mask = target[:, :, 0] != -2.0
    
    if align_inds is not None:
        preds_aligned = align_by_parts(preds, align_inds=align_inds)
        if trans is not None:
            preds_aligned += trans
        target_aligned = align_by_parts(target, align_inds=align_inds)
    else:
        preds_aligned, target_aligned = preds, target
    
    mpjpe_each = compute_mpjpe(
        preds_aligned, target_aligned, valid_mask=valid_mask, sample_wise=sample_wise
    )
    return mpjpe_each


def calc_accel(preds: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Calculate mean joint acceleration error.
    
    Often referred to as "Protocol #1" in many papers.
    
    Args:
        preds: Predicted joint positions [batch, joints, 3].
        target: Target joint positions [batch, joints, 3].
    
    Returns:
        Acceleration error for each sample.
    """
    assert preds.shape == target.shape, f"Shape mismatch: {preds.shape} vs {target.shape}"
    assert preds.dim() == 3
    
    accel_gt = target[:-2] - 2 * target[1:-1] + target[2:]
    accel_pred = preds[:-2] - 2 * preds[1:-1] + preds[2:]
    normed = torch.linalg.norm(accel_pred - accel_gt, dim=-1)
    accel_seq = normed.mean(1)
    return accel_seq


def calc_pampjpe(
    preds: torch.Tensor,
    target: torch.Tensor,
    sample_wise: bool = True,
    return_transform_mat: bool = False
) -> torch.Tensor:
    """Calculate Procrustes-Aligned MPJPE (PA-MPJPE).
    
    Applies optimal similarity transform before computing MPJPE.
    
    Args:
        preds: Predicted joint positions [batch, joints, 3].
        target: Target joint positions [batch, joints, 3].
        sample_wise: Whether to return per-sample metrics.
        return_transform_mat: Whether to return transformation matrix.
    
    Returns:
        PA-MPJPE values, optionally with transformation matrix.
    """
    target, preds = target.float(), preds.float()
    
    preds_tranformed, PA_transform = batch_compute_similarity_transform_torch(preds, target)
    pa_mpjpe_each = compute_mpjpe(preds_tranformed, target, sample_wise=sample_wise)
    pa_mpjpe_each[torch.isnan(pa_mpjpe_each)] = 0
    if return_transform_mat:
        return pa_mpjpe_each, PA_transform
    else:
        return pa_mpjpe_each


# from action2motion
def calculate_diversity_multimodality(activations,
                                      labels,
                                      num_labels,
                                      diversity_times=200,
                                      multimodality_times=20):
    labels = labels.long()
    num_motions = activations.shape[0]  # len(labels)
    activation = activation * EMB_SCALE
    diversity = 0

    first_indices = np.random.randint(0, num_motions, diversity_times)
    second_indices = np.random.randint(0, num_motions, diversity_times)
    for first_idx, second_idx in zip(first_indices, second_indices):
        diversity += torch.dist(activations[first_idx, :],
                                activations[second_idx, :])
    diversity /= diversity_times

    multimodality = 0
    label_quotas = np.zeros(num_labels)
    label_quotas[labels.unique(
    )] = multimodality_times  # if a label does not appear in batch, its quota remains zero
    while np.any(label_quotas > 0):
        # print(label_quotas)
        first_idx = np.random.randint(0, num_motions)
        first_label = labels[first_idx]
        if not label_quotas[first_label]:
            continue

        second_idx = np.random.randint(0, num_motions)
        second_label = labels[second_idx]
        while first_label != second_label:
            second_idx = np.random.randint(0, num_motions)
            second_label = labels[second_idx]

        label_quotas[first_label] -= 1

        first_activation = activations[first_idx, :]
        second_activation = activations[second_idx, :]
        multimodality += torch.dist(first_activation, second_activation)

    multimodality /= (multimodality_times * num_labels)

    return diversity, multimodality


def calculate_fid(statistics_1: tuple, statistics_2: tuple) -> float:
    """Calculate Fréchet Inception Distance.
    
    Args:
        statistics_1: Tuple of (mean, covariance) for first distribution.
        statistics_2: Tuple of (mean, covariance) for second distribution.
    
    Returns:
        FID score.
    """
    return calculate_frechet_distance_np(
        statistics_1[0], statistics_1[1], statistics_2[0], statistics_2[1]
    )


def calculate_kid(
    real_activations: torch.Tensor, generated_activations: torch.Tensor
) -> tuple:
    """Calculate Kernel Inception Distance (KID).
    
    Args:
        real_activations: Real data activations.
        generated_activations: Generated data activations.
    
    Returns:
        Tuple of (mean, std) of KID values.
    """
    kid_values = polynomial_mmd_averages(real_activations, generated_activations, n_subsets=100)
    results = (kid_values[0].mean(), kid_values[0].std())
    return results


def polynomial_mmd_averages(
    codes_g: np.ndarray,
    codes_r: np.ndarray,
    n_subsets: int = 50,
    subset_size: int = 1000,
    ret_var: bool = True,
    output=sys.stdout,
    **kernel_args
) -> tuple:
    """Compute polynomial MMD averages for KID calculation.
    
    From: https://github.com/abdulfatir/gan-metrics-pytorch/blob/master/kid_score.py
    
    Args:
        codes_g: Generated sample codes.
        codes_r: Real sample codes.
        n_subsets: Number of subsets to average over.
        subset_size: Size of each subset.
        ret_var: Whether to return variance.
        output: Output stream for logging.
        **kernel_args: Additional kernel arguments.
    
    Returns:
        Tuple of (mmds, vars) if ret_var else just mmds.
    """
    m = min(codes_g.shape[0], codes_r.shape[0])
    mmds = np.zeros(n_subsets)
    if ret_var:
        vars = np.zeros(n_subsets)
    choice = np.random.choice

    replace = subset_size < len(codes_g)

    for i in range(n_subsets):
        g = codes_g[choice(len(codes_g), subset_size, replace=replace)]
        r = codes_r[choice(len(codes_r), subset_size, replace=replace)]
        o = polynomial_mmd(g, r, **kernel_args, var_at_m=m, ret_var=ret_var)
        if ret_var:
            mmds[i], vars[i] = o
        else:
            mmds[i] = o

    return (mmds, vars) if ret_var else mmds


def polynomial_mmd(
    codes_g: np.ndarray,
    codes_r: np.ndarray,
    degree: int = 3,
    gamma: float = None,
    coef0: float = 1,
    var_at_m: int = None,
    ret_var: bool = True
) -> tuple:
    """Compute polynomial Maximum Mean Discrepancy.
    
    Uses kernel k(x, y) = (gamma <x, y> + coef0)^degree.
    Default gamma is 1 / dim.
    
    Args:
        codes_g: Generated sample codes.
        codes_r: Real sample codes.
        degree: Polynomial degree.
        gamma: Kernel coefficient.
        coef0: Kernel constant term.
        var_at_m: Value at which to compute variance.
        ret_var: Whether to return variance.
    
    Returns:
        MMD value and optionally variance.
    """
    from sklearn.metrics.pairwise import polynomial_kernel
    
    # use  k(x, y) = (gamma <x, y> + coef0)^degree
    # default gamma is 1 / dim
    X = codes_g
    Y = codes_r

    K_XX = polynomial_kernel(X, degree=degree, gamma=gamma, coef0=coef0)
    K_YY = polynomial_kernel(Y, degree=degree, gamma=gamma, coef0=coef0)
    K_XY = polynomial_kernel(X, Y, degree=degree, gamma=gamma, coef0=coef0)

    return _mmd2_and_variance(K_XX,
                              K_XY,
                              K_YY,
                              var_at_m=var_at_m,
                              ret_var=ret_var)


def _mmd2_and_variance(K_XX,
                       K_XY,
                       K_YY,
                       unit_diagonal=False,
                       mmd_est='unbiased',
                       block_size=1024,
                       var_at_m=None,
                       ret_var=True):
    # based on
    # https://github.com/dougalsutherland/opt-mmd/blob/master/two_sample/mmd.py
    # but changed to not compute the full kernel matrix at once
    m = K_XX.shape[0]
    assert K_XX.shape == (m, m)
    assert K_XY.shape == (m, m)
    assert K_YY.shape == (m, m)
    if var_at_m is None:
        var_at_m = m

    # Get the various sums of kernels that we'll use
    # Kts drop the diagonal, but we don't need to compute them explicitly
    if unit_diagonal:
        diag_X = diag_Y = 1
        sum_diag_X = sum_diag_Y = m
        sum_diag2_X = sum_diag2_Y = m
    else:
        diag_X = np.diagonal(K_XX)
        diag_Y = np.diagonal(K_YY)

        sum_diag_X = diag_X.sum()
        sum_diag_Y = diag_Y.sum()

        sum_diag2_X = _sqn(diag_X)
        sum_diag2_Y = _sqn(diag_Y)

    Kt_XX_sums = K_XX.sum(axis=1) - diag_X
    Kt_YY_sums = K_YY.sum(axis=1) - diag_Y
    K_XY_sums_0 = K_XY.sum(axis=0)
    K_XY_sums_1 = K_XY.sum(axis=1)

    Kt_XX_sum = Kt_XX_sums.sum()
    Kt_YY_sum = Kt_YY_sums.sum()
    K_XY_sum = K_XY_sums_0.sum()

    if mmd_est == 'biased':
        mmd2 = ((Kt_XX_sum + sum_diag_X) / (m * m) + (Kt_YY_sum + sum_diag_Y) /
                (m * m) - 2 * K_XY_sum / (m * m))
    else:
        assert mmd_est in {'unbiased', 'u-statistic'}
        mmd2 = (Kt_XX_sum + Kt_YY_sum) / (m * (m - 1))
        if mmd_est == 'unbiased':
            mmd2 -= 2 * K_XY_sum / (m * m)
        else:
            mmd2 -= 2 * (K_XY_sum - np.trace(K_XY)) / (m * (m - 1))

    if not ret_var:
        return mmd2

    Kt_XX_2_sum = _sqn(K_XX) - sum_diag2_X
    Kt_YY_2_sum = _sqn(K_YY) - sum_diag2_Y
    K_XY_2_sum = _sqn(K_XY)

    dot_XX_XY = Kt_XX_sums.dot(K_XY_sums_1)
    dot_YY_YX = Kt_YY_sums.dot(K_XY_sums_0)

    m1 = m - 1
    m2 = m - 2
    zeta1_est = (
        1 / (m * m1 * m2) *
        (_sqn(Kt_XX_sums) - Kt_XX_2_sum + _sqn(Kt_YY_sums) - Kt_YY_2_sum) - 1 /
        (m * m1)**2 * (Kt_XX_sum**2 + Kt_YY_sum**2) + 1 / (m * m * m1) *
        (_sqn(K_XY_sums_1) + _sqn(K_XY_sums_0) - 2 * K_XY_2_sum) -
        2 / m**4 * K_XY_sum**2 - 2 / (m * m * m1) * (dot_XX_XY + dot_YY_YX) +
        2 / (m**3 * m1) * (Kt_XX_sum + Kt_YY_sum) * K_XY_sum)
    zeta2_est = (1 / (m * m1) * (Kt_XX_2_sum + Kt_YY_2_sum) - 1 / (m * m1)**2 *
                 (Kt_XX_sum**2 + Kt_YY_sum**2) + 2 / (m * m) * K_XY_2_sum -
                 2 / m**4 * K_XY_sum**2 - 4 / (m * m * m1) *
                 (dot_XX_XY + dot_YY_YX) + 4 / (m**3 * m1) *
                 (Kt_XX_sum + Kt_YY_sum) * K_XY_sum)
    var_est = (4 * (var_at_m - 2) / (var_at_m * (var_at_m - 1)) * zeta1_est +
               2 / (var_at_m * (var_at_m - 1)) * zeta2_est)

    return mmd2, var_est


def _sqn(arr):
    flat = np.ravel(arr)
    return flat.dot(flat)


def calculate_kid(real_activations, generated_activations):
    kid_values = polynomial_mmd_averages(real_activations,
                                         generated_activations,
                                         n_subsets=100)
    results = (kid_values[0].mean(), kid_values[0].std())
    return results

from mld.visualizer import run_visualization_hook

class MotionMetrics(Metric):
    """Unified motion evaluation metrics.
    
    This class consolidates all motion evaluation metrics into a single interface,
    making it easy to activate and compute all metrics simultaneously.
    
    Attributes:
        njoints: Number of joints in the skeleton (typically 22).
        jointstype: Type of joint representation ('mmm' or 'humanml3d').
        force_in_meter: Whether to return metrics in meters.
        align_root: Whether to align root joints for MR metrics.
        top_k: Top-k value for R-precision calculation.
        R_size: Batch size for R-precision calculation.
        diversity_times: Number of samples for diversity calculation.
        mm_num_times: Number of times for multi-modality calculation.
    """
    
    def __init__(
        self,
        njoints: int = 22,
        jointstype: str = "mmm",
        force_in_meter: bool = True,
        align_root: bool = True,
        top_k: int = 3,
        R_size: int = 96,
        diversity_times: int = 300,
        mm_num_times: int = 10,
        dist_sync_on_step: bool = True,
        **kwargs
    ):
        """Initialize MotionMetrics.
        
        Args:
            njoints: Number of joints in the skeleton.
            jointstype: Type of joint representation.
            force_in_meter: Whether to return metrics in meters.
            align_root: Whether to align root joints.
            top_k: Top-k for R-precision.
            R_size: Batch size for R-precision.
            diversity_times: Number of samples for diversity.
            mm_num_times: Number of times for multi-modality.
            dist_sync_on_step: Whether to sync metrics across devices.
            **kwargs: Additional arguments.
        """
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        
        if jointstype not in ["mmm", "humanml3d"]:
            raise NotImplementedError(f"Joint type '{jointstype}' is not implemented.")
        
        self.name = "Unified Motion Metrics"
        self.jointstype = jointstype
        self.force_in_meter = force_in_meter
        self.align_root = align_root
        self.top_k = top_k
        self.R_size = R_size
        self.diversity_times = diversity_times
        self.mm_num_times = mm_num_times
        
        # Common counters
        self.add_state("count", default=torch.tensor(0), dist_reduce_fx="sum")
        self.add_state("count_seq", default=torch.tensor(0), dist_reduce_fx="sum")
        
        # Initialize all metric categories
        self._init_ape_ave_metrics(njoints)
        self._init_mr_metrics()
        self._init_tm2t_metrics()
        self._init_mm_metrics()
        self._init_uncond_metrics()
        self._init_interhuman_metrics()
        
        # Loss managers for InterHuman metrics
        self.interloss_manager = InterLoss("l2", 22)
        self.loss_a_manager = GeometricLoss("l2", 22, "A")
        self.loss_b_manager = GeometricLoss("l2", 22, "B")
        
        # Temporary storage
        self.angle_error_deg = 0
        self.dist_sum = {'first': 0, 'second': 0, 'rela': 0}
        self.traj_err = {'first': [], 'second': [], 'rela': []}
        self.batch = []
        
        # Track which metric types are being used
        self._active_metric_types = set()
    
    def activate_metrics(self, metric_types: List[str]):
        """Activate specific metric types.
        
        Args:
            metric_types: List of metric types to activate, e.g.,
                ['TemosMetric', 'TM2TMetrics', 'MRMetrics', 'MMMetrics']
        """
        self._active_metric_types = set(metric_types)
    
    def reset_batch_flag(self):
        """Reset the batch counting flag.
        
        This should be called at the start of each new batch to ensure
        count and count_seq are updated exactly once per batch.
        """
        self._count_updated_this_batch = False
    
    def update(self, rs_set: dict, batch: dict, dataset_name: str = "humanml3d"):
        """Unified single-call update method for all activated metrics.
        
        This is the main entry point for updating metrics. Call this once per batch
        with the complete result set and batch data. The method will automatically
        update all activated metric types based on available data.
        
        Args:
            rs_set: Result set dictionary containing:
                - joints_rst: Reconstructed/generated joints
                - joints_ref: Reference joints
                - lat_t: Text latent embeddings (for TM2T)
                - lat_rm: Reconstructed motion latent embeddings (for TM2T)
                - lat_m: Ground truth motion latent embeddings (for TM2T)
                - m_rst: Generated motion (for TM2T visualization)
            batch: Batch dictionary containing:
                - length: Sequence lengths
                - text: Text descriptions (for TM2T)
            dataset_name: Name of dataset ('humanml3d', 'kit', 'interhuman')
        """
        lengths = batch["length"]
        
        # Update count only once per batch
        if not hasattr(self, '_count_updated_this_batch'):
            self._count_updated_this_batch = False
        
        if not self._count_updated_this_batch:
            self.count += sum(lengths)
            self.count_seq += len(lengths)
            self._count_updated_this_batch = True
        
        # Update TM2T metrics (prioritized - most commonly used)
        if 'TM2TMetrics' in self._active_metric_types:
            if 'lat_t' in rs_set and 'lat_rm' in rs_set and 'lat_m' in rs_set:
                self._update_tm2t(
                    rs_set["lat_t"],
                    rs_set["lat_rm"],
                    rs_set["lat_m"],
                    lengths,
                    text=batch.get('text'),
                    gen_motion=rs_set.get('m_rst'),
                    batch=[batch, rs_set]
                )
        
        # Update TemosMetric (APE/AVE and InterHuman metrics)
        if 'TemosMetric' in self._active_metric_types:
            if 'joints_rst' in rs_set and 'joints_ref' in rs_set:
                if dataset_name == 'interhuman':
                    # For InterHuman: update APE/AVE for each person separately
                    self._update_standard(
                        rs_set["joints_rst"][..., :22, :],
                        rs_set["joints_ref"][..., :22, :],
                        lengths
                    )
                    self._update_standard(
                        rs_set["joints_rst"][..., 22:, :],
                        rs_set["joints_ref"][..., 22:, :],
                        lengths
                    )
                    # Update InterHuman-specific interaction metrics
                    self._update_interhuman(
                        rs_set["joints_rst"],
                        rs_set["joints_ref"],
                        lengths,
                        flag_vis=True
                    )
                else:
                    # For other datasets: single update
                    self._update_standard(
                        rs_set["joints_rst"],
                        rs_set["joints_ref"],
                        lengths
                    )
        
        # Update MR metrics (less frequently changed)
        if 'MRMetrics' in self._active_metric_types:
            if 'joints_rst' in rs_set and 'joints_ref' in rs_set:
                self._update_mr_only(
                    rs_set["joints_rst"],
                    rs_set["joints_ref"],
                    lengths
                )
        
        # Update MM metrics (less frequently changed)
        if 'MMMetrics' in self._active_metric_types:
            if 'lat_rm' in rs_set:
                self._update_mm(
                    rs_set["lat_rm"].unsqueeze(0),
                    lengths
                )
    
    def _update_standard(self, jts_rst, jts_ref, lengths, **kwargs):
        """Update standard metrics (APE/AVE and MR).
        
        Args:
            jts_rst: Reconstructed/generated joints.
            jts_ref: Reference joints.
            lengths: Sequence lengths.
        """
        # Update APE/AVE if TemosMetric is active
        if 'TemosMetric' in self._active_metric_types:
            self.update_ape_ave(jts_rst, jts_ref, lengths)
    
    def _update_mr_only(self, jts_rst, jts_ref, lengths, **kwargs):
        """Update only MR metrics without APE/AVE.
        
        Args:
            jts_rst: Reconstructed/generated joints.
            jts_ref: Reference joints.
            lengths: Sequence lengths.
        """
        # Update MR metrics if MRMetrics is active
        if 'MRMetrics' in self._active_metric_types:
            self.update_mr(jts_rst, jts_ref, lengths)
    
    def _update_tm2t(self, text_emb, rec_emb, gt_emb, lengths, text=None, 
                     gen_motion=None, batch=None, **kwargs):
        """Update Text-to-Motion metrics.
        
        Args:
            text_emb: Text embeddings.
            rec_emb: Reconstructed motion embeddings.
            gt_emb: Ground truth motion embeddings.
            lengths: Sequence lengths.
            text: Text descriptions (optional).
            gen_motion: Generated motion (optional).
            batch: Batch data (optional).
        """
        self.update_tm2t(text_emb, rec_emb, gt_emb, lengths, text, gen_motion, batch)
    
    def _update_mm(self, mm_motion_embeddings, lengths, **kwargs):
        """Update Multi-Modality metrics.
        
        Args:
            mm_motion_embeddings: Multi-modal motion embeddings.
            lengths: Sequence lengths.
        """
        self.update_mm(mm_motion_embeddings, lengths)
    
    def _update_interhuman(self, jts_text, jts_ref, lengths, flag_vis=False, 
                           CT_FLAG=False, **kwargs):
        """Update InterHuman metrics.
        
        Args:
            jts_text: Generated joints.
            jts_ref: Reference joints.
            lengths: Sequence lengths.
            flag_vis: Whether to compute visualization metrics.
            CT_FLAG: Whether to compute control metrics.
        """
        self.update_interhuman(jts_text, jts_ref, lengths, flag_vis, CT_FLAG)
    
    def _init_ape_ave_metrics(self, njoints: int):
        """Initialize APE and AVE metrics."""
        # APE (Average Position Error) metrics
        self.add_state("APE_root", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("APE_traj", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("APE_pose", default=torch.zeros(njoints - 1), dist_reduce_fx="sum")
        self.add_state("APE_joints", default=torch.zeros(njoints), dist_reduce_fx="sum")
        self.APE_metrics = ["APE_root", "APE_traj", "APE_pose", "APE_joints"]
        
        # AVE (Average Velocity Error) metrics
        self.add_state("AVE_root", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("AVE_traj", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("AVE_pose", default=torch.zeros(njoints - 1), dist_reduce_fx="sum")
        self.add_state("AVE_joints", default=torch.zeros(njoints), dist_reduce_fx="sum")
        self.AVE_metrics = ["AVE_root", "AVE_traj", "AVE_pose", "AVE_joints"]
    
    def _init_mr_metrics(self):
        """Initialize Motion Reconstruction metrics."""
        self.add_state("MPJPE", default=torch.tensor([0.0]), dist_reduce_fx="sum")
        self.add_state("PAMPJPE", default=torch.tensor([0.0]), dist_reduce_fx="sum")
        self.add_state("ACCEL", default=torch.tensor([0.0]), dist_reduce_fx="sum")
        self.MR_metrics = ["MPJPE", "PAMPJPE", "ACCEL"]
    
    def _init_tm2t_metrics(self):
        """Initialize Text-to-Motion metrics."""
        # Matching scores
        self.add_state("Matching_score", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("gt_Matching_score", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.Matching_metrics = ["Matching_score", "gt_Matching_score"]
        
        # R-precision
        for k in range(1, self.top_k + 1):
            self.add_state(f"R_precision_top_{k}", default=torch.tensor(0.0), dist_reduce_fx="sum")
            self.add_state(f"gt_R_precision_top_{k}", default=torch.tensor(0.0), dist_reduce_fx="sum")
            self.Matching_metrics.extend([f"R_precision_top_{k}", f"gt_R_precision_top_{k}"])
        
        # FID
        self.add_state("FID", default=torch.tensor(0.0), dist_reduce_fx="sum")
        
        # Diversity
        self.add_state("Diversity", default=torch.tensor(0.0), dist_reduce_fx="sum")
        self.add_state("gt_Diversity", default=torch.tensor(0.0), dist_reduce_fx="sum")
        
        # Cached embeddings for TM2T
        self.add_state("text_embeddings", default=[], dist_reduce_fx=None)
        self.add_state("recmotion_embeddings", default=[], dist_reduce_fx=None)
        self.add_state("gtmotion_embeddings", default=[], dist_reduce_fx=None)
        self.add_state("gen_motion_list", default=[], dist_reduce_fx=None)
        
        self.TM2T_metrics = self.Matching_metrics + ["FID", "Diversity", "gt_Diversity"]
    
    def _init_mm_metrics(self):
        """Initialize Multi-Modality metrics."""
        self.add_state("MultiModality", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("mm_motion_embeddings", default=[], dist_reduce_fx=None)
        self.MM_metrics = ["MultiModality"]
    
    def _init_uncond_metrics(self):
        """Initialize Unconditional generation metrics."""
        self.add_state("KID_mean", default=torch.tensor(0.0), dist_reduce_fx="mean")
        self.add_state("KID_std", default=torch.tensor(0.0), dist_reduce_fx="mean")
        self.Uncond_metrics = ["KID_mean", "KID_std"]
    
    def _init_interhuman_metrics(self):
        """Initialize InterHuman-specific geometric metrics."""
        # InterHuman interaction metrics
        self.add_state("Inter_DM", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("Inter_JA", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("Inter_RO", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.IT_metrics = ["Inter_DM", "Inter_JA", "Inter_RO"]
        
        # Geometric metrics for person A
        self.add_state("GA_VEL", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("GA_BL", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("GA_FC", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("GA_POSE", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("GA_TR", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.GA_metrics = ["GA_VEL", "GA_BL", "GA_FC", "GA_POSE", "GA_TR"]
        
        # Geometric metrics for person B
        self.add_state("GB_VEL", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("GB_BL", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("GB_FC", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("GB_POSE", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.add_state("GB_TR", default=torch.tensor(0.), dist_reduce_fx="sum")
        self.GB_metrics = ["GB_VEL", "GB_BL", "GB_FC", "GB_POSE", "GB_TR"]
    
    def compute(self, sanity_flag: bool = False) -> dict:
        """Compute all activated metrics.
        
        Only computes metrics for activated metric types to avoid unnecessary
        computation. This respects the _active_metric_types setting.
        
        Args:
            sanity_flag: If True, skip computation (for sanity checks).
        
        Returns:
            Dictionary containing all computed metrics for activated types.
        """
        all_metrics = {}
        
        # Only compute metrics for activated types
        if 'TemosMetric' in self._active_metric_types:
            # Compute APE and AVE metrics
            all_metrics.update(self._compute_ape_ave_metrics())
            # Compute InterHuman metrics if data was provided
            all_metrics.update(self._compute_interhuman_metrics())
        
        if 'MRMetrics' in self._active_metric_types:
            # Compute MR metrics
            all_metrics.update(self._compute_mr_metrics())
        
        if 'TM2TMetrics' in self._active_metric_types and not sanity_flag and self.count_seq >= 900:
            # Compute TM2T metrics
            all_metrics.update(self._compute_tm2t_metrics())
        
        if 'MMMetrics' in self._active_metric_types and not sanity_flag:
            # Compute MM metrics
            all_metrics.update(self._compute_mm_metrics())
        
        # Uncond metrics (if needed)
        if 'UncondMetrics' in self._active_metric_types and not sanity_flag:
            all_metrics.update(self._compute_uncond_metrics())
        
        return all_metrics
    
    def _compute_ape_ave_metrics(self) -> dict:
        """Compute APE and AVE metrics."""
        count = self.count
        count_seq = self.count_seq
        metrics = {}
        
        # APE metrics
        if count > 0:
            for metric in self.APE_metrics:
                metrics[metric] = getattr(self, metric) / count
            metrics["APE_mean_pose"] = self.APE_pose.mean() / count
            metrics["APE_mean_joints"] = self.APE_joints.mean() / count
            metrics.pop("APE_pose")
            metrics.pop("APE_joints")
        
        # AVE metrics
        if count_seq > 0:
            for metric in self.AVE_metrics:
                metrics[metric] = getattr(self, metric) / count_seq
            metrics["AVE_mean_pose"] = self.AVE_pose.mean() / count_seq
            metrics["AVE_mean_joints"] = self.AVE_joints.mean() / count_seq
            metrics.pop("AVE_pose")
            metrics.pop("AVE_joints")
        
        return metrics
    
    def _compute_mr_metrics(self) -> dict:
        """Compute Motion Reconstruction metrics."""
        if self.force_in_meter:
            factor = 1000.0
        else:
            factor = 1.0
        
        count = self.count
        count_seq = self.count_seq
        
        mr_metrics = {}
        if count > 0:
            mr_metrics["MPJPE"] = self.MPJPE / count * factor
            mr_metrics["PAMPJPE"] = self.PAMPJPE / count * factor
        if count - 2 * count_seq > 0:
            mr_metrics["ACCEL"] = self.ACCEL / (count - 2 * count_seq) * factor
        
        return mr_metrics
    
    def _compute_tm2t_metrics(self) -> dict:
        """Compute Text-to-Motion metrics."""
        count_seq = self.count_seq.item()
        metrics = {}
        
        if len(self.text_embeddings) == 0 or count_seq < self.R_size:
            return metrics
        
        # Concatenate all embeddings
        shuffle_idx = torch.randperm(count_seq)
        all_texts = torch.cat(self.text_embeddings, axis=0).cpu()[shuffle_idx, :]
        all_genmotions = torch.cat(self.recmotion_embeddings, axis=0).cpu()[shuffle_idx, :]
        all_gtmotions = torch.cat(self.gtmotion_embeddings, axis=0).cpu()[shuffle_idx, :]
        all_gen_motion = torch.cat(self.gen_motion_list, axis=0).cpu()[shuffle_idx, :]
        
        # Compute R-precision for generated motions
        top_k_mat = torch.zeros((self.top_k,))
        R_count = count_seq // self.R_size * self.R_size
        
        for i in range(count_seq // self.R_size):
            group_texts = all_texts[i * self.R_size:(i + 1) * self.R_size]
            group_motions = all_genmotions[i * self.R_size:(i + 1) * self.R_size]
            dist_mat = euclidean_distance_matrix(group_texts, group_motions).nan_to_num()
            self.Matching_score += dist_mat.trace()
            argsmax = torch.argsort(dist_mat, dim=1)
            top_k_mat += calculate_top_k(argsmax, top_k=self.top_k).sum(axis=0)
        
        metrics["Matching_score"] = self.Matching_score / R_count
        for k in range(self.top_k):
            metrics[f"R_precision_top_{k+1}"] = top_k_mat[k] / R_count
        
        # Compute R-precision for ground truth
        top_k_mat_gt = torch.zeros((self.top_k,))
        for i in range(count_seq // self.R_size):
            group_texts = all_texts[i * self.R_size:(i + 1) * self.R_size]
            group_motions = all_gtmotions[i * self.R_size:(i + 1) * self.R_size]
            dist_mat = euclidean_distance_matrix(group_texts, group_motions).nan_to_num()
            self.gt_Matching_score += dist_mat.trace()
            argsmax = torch.argsort(dist_mat, dim=1)
            top_k_mat_gt += calculate_top_k(argsmax, top_k=self.top_k).sum(axis=0)
        
        metrics["gt_Matching_score"] = self.gt_Matching_score / R_count
        for k in range(self.top_k):
            metrics[f"gt_R_precision_top_{k+1}"] = top_k_mat_gt[k] / R_count
        
        # Compute FID
        all_genmotions_np = all_genmotions.numpy()
        all_gtmotions_np = all_gtmotions.numpy()
        
        mu, cov = calculate_activation_statistics_np(all_genmotions_np)
        gt_mu, gt_cov = calculate_activation_statistics_np(all_gtmotions_np)
        metrics["FID"] = calculate_frechet_distance_np(gt_mu, gt_cov, mu, cov)
        os.environ["mld_fid"] = str(metrics["FID"].item())
        
        # Visualize results if needed
        if len(self.batch) > 0:
            for _, b in enumerate(self.batch):
                run_visualization_hook(
                    batch=b[0],
                    joints_rst=b[1]["joints_rst"],
                    joints_ref=b[1]["joints_ref"],
                    gen_batch=b[1]['m_rst'] if b[1].get('render_predictions', False) or int(os.environ.get('mld_current_epoch', 0)) > 20 else b[1]['m_ref'],
                    render_predictions=b[1].get('render_predictions', False),
                )
            self.batch = []


        # Compute Diversity
        if count_seq > self.diversity_times:
            metrics["Diversity"] = calculate_diversity_np(all_genmotions_np, self.diversity_times)
            metrics["gt_Diversity"] = calculate_diversity_np(all_gtmotions_np, self.diversity_times)
        
        return metrics
    
    def _compute_mm_metrics(self) -> dict:
        """Compute Multi-Modality metrics."""
        metrics = {}
        
        if len(self.mm_motion_embeddings) > 0:
            all_mm_motions = torch.cat(self.mm_motion_embeddings, axis=0).cpu().numpy()
            metrics['MultiModality'] = calculate_multimodality_np(all_mm_motions, self.mm_num_times)
        
        return metrics
    
    def _compute_uncond_metrics(self) -> dict:
        """Compute Unconditional generation metrics."""
        metrics = {}
        
        if len(self.recmotion_embeddings) == 0 or len(self.gtmotion_embeddings) == 0:
            return metrics
        
        all_gtmotions = torch.cat(self.gtmotion_embeddings, axis=0).cpu()
        all_genmotions = torch.cat(self.recmotion_embeddings, axis=0).cpu()
        
        # Compute KID
        KID_mean, KID_std = calculate_kid(all_gtmotions, all_genmotions)
        metrics["KID_mean"] = KID_mean
        metrics["KID_std"] = KID_std
        
        # Compute FID (already computed in TM2T if available)
        # Compute Diversity (already computed in TM2T if available)
        
        return metrics
    
    def _compute_interhuman_metrics(self) -> dict:
        """Compute InterHuman-specific metrics."""
        count_seq = self.count_seq
        metrics = {}
        
        if count_seq > 0:
            for metric in self.GA_metrics:
                metrics[metric] = getattr(self, metric)
            for metric in self.GB_metrics:
                metrics[metric] = getattr(self, metric)
            for metric in self.IT_metrics:
                metrics[metric] = getattr(self, metric)
        
        # Reset temporary storage
        self.angle_error_deg = 0
        
        return metrics
    
    def update_ape_ave(self, jts_text: Tensor, jts_ref: Tensor, lengths: List[int]):
        """Update APE and AVE metrics.
        
        Args:
            jts_text: Generated joint positions [batch, seq, 22, 3].
            jts_ref: Reference joint positions [batch, seq, 22, 3].
            lengths: Sequence lengths for each sample.
        """
        # Note: count/count_seq are updated in _update_standard to avoid duplication
        jts_text_t, poses_text, root_text, traj_text = self._ih_transform(jts_text, lengths)
        jts_ref_t, poses_ref, root_ref, traj_ref = self._ih_transform(jts_ref, lengths)
        
        for i in range(len(lengths)):
            self.APE_root += l2_norm(root_text[i], root_ref[i], dim=1).sum()
            self.APE_pose += l2_norm(poses_text[i], poses_ref[i], dim=2).sum(0)
            self.APE_traj += l2_norm(traj_text[i], traj_ref[i], dim=1).sum()
            self.APE_joints += l2_norm(jts_text_t[i], jts_ref_t[i], dim=2).sum(0)
            
            root_sigma_text = variance(root_text[i], lengths[i], dim=0)
            root_sigma_ref = variance(root_ref[i], lengths[i], dim=0)
            self.AVE_root += l2_norm(root_sigma_text, root_sigma_ref, dim=0)
            
            traj_sigma_text = variance(traj_text[i], lengths[i], dim=0)
            traj_sigma_ref = variance(traj_ref[i], lengths[i], dim=0)
            self.AVE_traj += l2_norm(traj_sigma_text, traj_sigma_ref, dim=0)
            
            poses_sigma_text = variance(poses_text[i], lengths[i], dim=0)
            poses_sigma_ref = variance(poses_ref[i], lengths[i], dim=0)
            self.AVE_pose += l2_norm(poses_sigma_text, poses_sigma_ref, dim=1)
            
            jts_sigma_text = variance(jts_text_t[i], lengths[i], dim=0)
            jts_sigma_ref = variance(jts_ref_t[i], lengths[i], dim=0)
            self.AVE_joints += l2_norm(jts_sigma_text, jts_sigma_ref, dim=1)
    
    def update_mr(self, joints_rst: Tensor, joints_ref: Tensor, lengths: List[int]):
        """Update Motion Reconstruction metrics.
        
        Args:
            joints_rst: Reconstructed joint positions [batch, seq, 22, 3].
            joints_ref: Reference joint positions [batch, seq, 22, 3].
            lengths: Sequence lengths for each sample.
        """
        # Note: count/count_seq are updated in _update_standard to avoid duplication
        assert joints_rst.shape == joints_ref.shape
        assert joints_rst.dim() == 4
        
        # Move to CPU to avoid CUDA errors
        rst = joints_rst.detach().cpu()
        ref = joints_ref.detach().cpu()
        
        # Determine alignment indices
        if self.align_root and self.jointstype in ['mmm', 'humanml3d']:
            align_inds = [0]
        else:
            align_inds = None
        
        for i in range(len(lengths)):
            self.MPJPE += torch.sum(calc_mpjpe(rst[i], ref[i], align_inds=align_inds))
            self.PAMPJPE += torch.sum(calc_pampjpe(rst[i], ref[i]))
            self.ACCEL += torch.sum(calc_accel(rst[i], ref[i]))
    
    def update_tm2t(
        self,
        text_embeddings: Tensor,
        recmotion_embeddings: Tensor,
        gtmotion_embeddings: Tensor,
        lengths: List[int],
        text: Optional[List] = None,
        gen_motion: Optional[Tensor] = None,
        batch: Optional[Tuple] = None,
    ):
        """Update Text-to-Motion metrics.
        
        Args:
            text_embeddings: Text embeddings.
            recmotion_embeddings: Generated motion embeddings.
            gtmotion_embeddings: Ground truth motion embeddings.
            lengths: Sequence lengths.
            text: Text descriptions (optional).
            gen_motion: Generated motion data (optional).
            batch: Batch data for visualization (optional).
        """
        # Note: count/count_seq are updated in _update_tm2t to avoid duplication
        
        # Flatten embeddings
        text_embeddings = torch.flatten(text_embeddings, start_dim=1).detach()
        recmotion_embeddings = torch.flatten(recmotion_embeddings, start_dim=1).detach()
        gtmotion_embeddings = torch.flatten(gtmotion_embeddings, start_dim=1).detach()
        
        # Store embeddings
        self.text_embeddings.append(text_embeddings)
        self.recmotion_embeddings.append(recmotion_embeddings)
        self.gtmotion_embeddings.append(gtmotion_embeddings)
        
        if gen_motion is not None:
            self.gen_motion_list.append(gen_motion)
        
        if batch is not None:
            self.batch.append(batch)
    
    def update_mm(self, mm_motion_embeddings: Tensor, lengths: List[int]):
        """Update Multi-Modality metrics.
        
        Args:
            mm_motion_embeddings: Multi-modal motion embeddings.
            lengths: Sequence lengths.
        """
        # Note: count/count_seq are updated in _update_mm to avoid duplication
        self.mm_motion_embeddings.append(mm_motion_embeddings)
    
    def update_uncond(
        self,
        gtmotion_embeddings: Tensor,
        lengths: List[int],
        recmotion_embeddings: Optional[Tensor] = None,
    ):
        """Update Unconditional generation metrics.
        
        Args:
            gtmotion_embeddings: Ground truth motion embeddings.
            lengths: Sequence lengths.
            recmotion_embeddings: Generated motion embeddings (optional).
        """
        # Note: count is handled by caller
        self.count += sum(lengths)
        self.count_seq += len(lengths)
        
        if recmotion_embeddings is not None:
            recmotion_embeddings = torch.flatten(recmotion_embeddings, start_dim=1).detach()
            self.recmotion_embeddings.append(recmotion_embeddings)
        
        gtmotion_embeddings = torch.flatten(gtmotion_embeddings, start_dim=1).detach()
        self.gtmotion_embeddings.append(gtmotion_embeddings)
    
    def update_interhuman(
        self,
        jts_text: Tensor,
        jts_ref: Tensor,
        lengths: List[int],
        flag_vis: bool = False,
        CT_FLAG: bool = False
    ):
        """Update InterHuman-specific geometric metrics.
        
        Args:
            jts_text: Generated joint positions [batch, seq, 44, 3].
            jts_ref: Reference joint positions [batch, seq, 44, 3].
            lengths: Sequence lengths.
            flag_vis: Whether to compute visualization metrics.
            CT_FLAG: Whether to compute control metrics.
        """
        # Note: count/count_seq are updated in _update_interhuman to avoid duplication
        if CT_FLAG:
            # Control metrics (not currently used)
            return
        
        if flag_vis:
            
            prediction = jts_text
            target = jts_ref
            mask = lengths_to_mask(torch.tensor(lengths), device=jts_text.device)
            mask = mask.int().unsqueeze(-1).expand(-1, -1, 2).unsqueeze(-1)
            timestep_mask = torch.ones_like(prediction[..., 0, 0, 0])
            
            # Compute interaction losses
            self.interloss_manager.forward(prediction, target, mask, timestep_mask)
            self.loss_a_manager.forward(
                prediction[..., :22, :], target[..., :22, :], mask[..., 0, :], timestep_mask
            )
            self.loss_b_manager.forward(
                prediction[..., 22:, :], target[..., 22:, :], mask[..., 0, :], timestep_mask
            )
            
            # Store metrics
            self.Inter_DM += self.interloss_manager.losses['DM'].detach()
            self.Inter_JA += self.interloss_manager.losses['JA'].detach()
            self.Inter_RO += self.interloss_manager.losses['RO'].detach()

            self.GA_VEL += self.loss_a_manager.losses["VEL_A"].detach()
            self.GA_BL += self.loss_a_manager.losses["BL_A"].detach()
            self.GA_FC += self.loss_a_manager.losses["FC_A"].detach()
            self.GA_POSE += self.loss_a_manager.losses["POSE_A"].detach()
            self.GA_TR += self.loss_a_manager.losses["TR_A"].detach()

            self.GB_VEL += self.loss_b_manager.losses["VEL_B"].detach()
            self.GB_BL += self.loss_b_manager.losses["BL_B"].detach()
            self.GB_FC += self.loss_b_manager.losses["FC_B"].detach()
            self.GB_POSE += self.loss_b_manager.losses["POSE_B"].detach()
            self.GB_TR += self.loss_b_manager.losses["TR_B"].detach()
    
    def _ih_transform(
        self, joints: Tensor, lengths: List[int]
    ) -> Tuple[List[Tensor], List[Tensor], List[Tensor], List[Tensor]]:
        """Transform joint data for InterHuman metrics.
        
        Args:
            joints: Joint positions [batch, seq, 22, 3].
            lengths: Sequence lengths.
        
        Returns:
            Tuple of (poses, poses_local, root, trajectory).
        """
        poses = joints
        poses_local = joints[:, :, 1:, :]
        root = joints[:, :, 0, :]
        trajectory = joints[:, :, 0, [0, 2]]
        
        if self.force_in_meter:
            if self.jointstype == 'mmm':
                factor = 1000.0
            elif self.jointstype == 'humanml3d':
                factor = 1000.0 * 0.75 / 480.0
            else:
                factor = 1000.0
            
            return (
                remove_padding(poses / factor, lengths),
                remove_padding(poses_local / factor, lengths),
                remove_padding(root / factor, lengths),
                remove_padding(trajectory / factor, lengths)
            )
        else:
            return (
                remove_padding(poses, lengths),
                remove_padding(poses_local, lengths),
                remove_padding(root, lengths),
                remove_padding(trajectory, lengths)
            )
