"""3-D PSNR metric."""
from __future__ import annotations

import math
import numpy as np
import torch


def psnr_3d(
    pred: torch.Tensor,
    target: torch.Tensor,
    data_range: float = 1.0,
) -> float:
    """Compute 3-D PSNR in dB.

    Parameters
    ----------
    pred, target : ``(B, 1, D, H, W)`` tensors.
    data_range : Peak signal value (1.0 for normalised volumes).

    Returns
    -------
    float — mean PSNR over the batch.
    """
    mse = ((pred - target) ** 2).mean(dim=(1, 2, 3, 4))  # per volume
    psnr = 10 * torch.log10(data_range ** 2 / (mse + 1e-8))
    return float(psnr.mean())
