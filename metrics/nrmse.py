"""Normalised RMSE — scanner-independent quality metric."""
from __future__ import annotations

import torch


def nrmse(
    pred: torch.Tensor,
    target: torch.Tensor,
    normalisation: str = "euclidean",
) -> float:
    """Normalised Root Mean Squared Error.

    Parameters
    ----------
    pred, target : ``(B, C, D, H, W)`` tensors.
    normalisation:
        ``"euclidean"`` — RMSE / ‖target‖_F  (standard MRI convention).
        ``"range"``     — RMSE / (max − min).
        ``"mean"``      — RMSE / mean(|target|).

    Returns
    -------
    float — mean NRMSE over the batch.
    """
    B = pred.shape[0]
    diff = pred - target
    rmse = torch.sqrt((diff ** 2).reshape(B, -1).mean(dim=1))

    if normalisation == "euclidean":
        norm = torch.sqrt((target ** 2).reshape(B, -1).mean(dim=1)) + 1e-8
    elif normalisation == "range":
        tmin = target.reshape(B, -1).min(dim=1).values
        tmax = target.reshape(B, -1).max(dim=1).values
        norm = (tmax - tmin).clamp(min=1e-8)
    elif normalisation == "mean":
        norm = target.reshape(B, -1).abs().mean(dim=1).clamp(min=1e-8)
    else:
        raise ValueError(f"Unknown normalisation: {normalisation}")

    return float((rmse / norm).mean())
