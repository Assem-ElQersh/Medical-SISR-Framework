"""Uncertainty inference: MC-Dropout and ensemble output maps."""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import torch

from .sliding_window import sliding_window_inference


def uncertainty_inference(
    volume: torch.Tensor,
    model: Callable,
    patch_size: int = 32,
    scale: Tuple[int, int, int] = (4, 1, 1),
    overlap: float = 0.5,
    n_samples: int = 16,
    device: Optional[torch.device] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Run MC-Dropout or ensemble uncertainty inference.

    Performs ``n_samples`` stochastic forward passes through the model
    (with dropout enabled) and returns the mean and variance maps.

    Parameters
    ----------
    volume : ``(1, 1, D, H, W)`` LR input.
    model : SR model with ``uncertainty=True`` support.
    n_samples : Number of MC samples.
    device : Inference device.

    Returns
    -------
    mean : ``(1, 1, D*sd, H*sh, W*sw)`` mean SR.
    variance : ``(1, 1, D*sd, H*sh, W*sw)`` predictive variance.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Enable dropout for MC sampling
    def mc_forward(x: torch.Tensor) -> torch.Tensor:
        mean, var = model.forward(x, uncertainty=True, n_samples=n_samples)
        return mean  # return mean for the sliding window blender

    # For full uncertainty, we run sliding window once per MC sample
    model.eval()
    preds = []
    for _ in range(n_samples):
        # Enable dropout manually
        for m in model.modules():
            if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout3d)):
                m.train()

        pred = sliding_window_inference(
            volume, model, patch_size, scale, overlap, device=device
        )
        preds.append(pred)

    # Disable dropout
    model.eval()

    preds_t = torch.stack(preds, dim=0)
    mean = preds_t.mean(0)
    variance = preds_t.var(0)
    return mean, variance
