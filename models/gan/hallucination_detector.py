"""Post-hoc hallucination detection for medical GAN SR outputs."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn.functional as F


def _gradient_magnitude_3d(vol: torch.Tensor) -> torch.Tensor:
    """Compute per-voxel gradient magnitude via finite differences.

    Parameters
    ----------
    vol : ``(B, C, D, H, W)``

    Returns
    -------
    ``(B, C, D-1, H-1, W-1)`` gradient magnitude tensor.
    """
    gd = vol[:, :, 1:, :, :] - vol[:, :, :-1, :, :]
    gh = vol[:, :, :, 1:, :] - vol[:, :, :, :-1, :]
    gw = vol[:, :, :, :, 1:] - vol[:, :, :, :, :-1]

    # Crop to common spatial size
    min_d = min(gd.shape[2], gh.shape[2], gw.shape[2])
    min_h = min(gd.shape[3], gh.shape[3], gw.shape[3])
    min_w = min(gd.shape[4], gh.shape[4], gw.shape[4])

    gd = gd[:, :, :min_d, :min_h, :min_w]
    gh = gh[:, :, :min_d, :min_h, :min_w]
    gw = gw[:, :, :min_d, :min_h, :min_w]

    return (gd ** 2 + gh ** 2 + gw ** 2).sqrt()


def detect_hallucinations(
    sr: torch.Tensor,
    lr_bicubic: torch.Tensor,
    threshold: float = 0.15,
    smooth_sigma: float = 1.0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Detect hallucinated regions in a GAN SR output.

    Strategy: regions where the SR gradient magnitude substantially
    exceeds that of the bicubic baseline (a structure-preserving but
    hallucination-free reference) are flagged as potentially hallucinated.

    Parameters
    ----------
    sr : ``(B, C, D, H, W)`` — GAN super-resolved volume.
    lr_bicubic : ``(B, C, D, H, W)`` — bicubic upsampled LR (same shape as sr).
    threshold : float
        Relative excess gradient ratio above which a voxel is flagged.
        E.g. 0.15 → flag when ``|∇SR| > (1 + 0.15) × |∇bicubic|``.
    smooth_sigma : float
        Light Gaussian smoothing applied to gradient maps before comparison.

    Returns
    -------
    hallucination_map : ``(B, 1, D', H', W')`` float in [0, 1] — soft mask.
    is_hallucinated : ``(B,)`` bool — True if any voxel exceeds threshold.
    """
    if sr.shape != lr_bicubic.shape:
        lr_bicubic = F.interpolate(
            lr_bicubic, size=sr.shape[-3:], mode="trilinear", align_corners=False
        )

    grad_sr = _gradient_magnitude_3d(sr)
    grad_ref = _gradient_magnitude_3d(lr_bicubic)

    # Optional light smoothing to reduce noise sensitivity
    if smooth_sigma > 0:
        k = max(3, int(smooth_sigma * 2) | 1)  # ensure odd
        pad = k // 2
        weight = torch.ones(1, 1, k, k, k, device=sr.device) / (k ** 3)
        C = grad_sr.shape[1]
        w_c = weight.expand(C, 1, k, k, k)
        grad_sr = F.conv3d(grad_sr, w_c, padding=pad, groups=C)
        grad_ref = F.conv3d(grad_ref, w_c, padding=pad, groups=C)

    excess = (grad_sr - grad_ref * (1 + threshold)).clamp(min=0)
    # Normalise to [0, 1] soft hallucination probability
    hall_map = (excess / (excess.amax(dim=(-3, -2, -1), keepdim=True) + 1e-8))
    hall_map = hall_map.mean(dim=1, keepdim=True)  # collapse channels → (B,1,D',H',W')

    is_hallucinated = (hall_map > 0.5).any(dim=(-4, -3, -2, -1)).squeeze(-1)
    return hall_map, is_hallucinated


def hallucination_score(
    sr: torch.Tensor,
    lr_bicubic: torch.Tensor,
    threshold: float = 0.15,
) -> float:
    """Return mean hallucination score ∈ [0, 1] over the batch.

    Convenience wrapper around :func:`detect_hallucinations`.

    Returns
    -------
    float — 0 means no hallucination detected; 1 means fully flagged.
    """
    hall_map, _ = detect_hallucinations(sr, lr_bicubic, threshold)
    return float(hall_map.mean())
