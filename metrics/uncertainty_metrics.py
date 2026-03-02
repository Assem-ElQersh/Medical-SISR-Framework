"""Uncertainty calibration metrics: ECE, sharpness, coverage."""
from __future__ import annotations

from typing import List, Tuple

import numpy as np
import torch


def ece(
    errors: torch.Tensor,
    variances: torch.Tensor,
    n_bins: int = 10,
) -> float:
    """Expected Calibration Error for regression uncertainty.

    A model is calibrated if the empirical frequency of errors below the
    predicted std matches the Gaussian CDF.

    Parameters
    ----------
    errors : ``(N,)`` — |pred - target| per sample.
    variances : ``(N,)`` — predicted variance per sample.
    n_bins : Number of confidence bins.

    Returns
    -------
    float — ECE (lower is better).
    """
    stds = variances.sqrt().cpu().numpy()
    errs = errors.cpu().numpy()
    # Sort by predicted std
    idx = np.argsort(stds)
    stds = stds[idx]
    errs = errs[idx]

    n = len(errs)
    bin_size = n // n_bins
    ece_val = 0.0
    for i in range(n_bins):
        start = i * bin_size
        end = start + bin_size if i < n_bins - 1 else n
        bin_stds = stds[start:end]
        bin_errs = errs[start:end]
        expected_conf = float(np.mean(np.abs(np.random.randn(1000)) < 1.0))
        empirical_conf = float(np.mean(bin_errs < bin_stds))
        ece_val += abs(expected_conf - empirical_conf) * (end - start) / n

    return ece_val


def sharpness(variances: torch.Tensor) -> float:
    """Mean predicted variance (sharpness — lower = sharper predictions).

    Parameters
    ----------
    variances : ``(N,)`` or ``(N, ...)`` — predicted variance maps.

    Returns
    -------
    float — mean variance.
    """
    return float(variances.mean())


def coverage(
    pred: torch.Tensor,
    lower: torch.Tensor,
    upper: torch.Tensor,
    target: torch.Tensor,
) -> float:
    """Empirical coverage of prediction intervals.

    Returns the fraction of target voxels that fall within [lower, upper].

    Parameters
    ----------
    pred, lower, upper, target : same shape tensors.

    Returns
    -------
    float — empirical coverage ∈ [0, 1] (should be ≥ 1 - alpha).
    """
    in_interval = ((target >= lower) & (target <= upper)).float()
    return float(in_interval.mean())
