"""3-D SSIM metric (evaluation, not loss)."""
from __future__ import annotations

import torch
from losses.ssim_loss import ssim_3d


def ssim_3d_metric(
    pred: torch.Tensor,
    target: torch.Tensor,
    window_size: int = 7,
    data_range: float = 1.0,
) -> float:
    """Compute 3-D SSIM between pred and target.

    Returns
    -------
    float — mean SSIM ∈ [0, 1].
    """
    return float(ssim_3d(pred, target, window_size=window_size,
                          data_range=data_range))
