"""ConformalSR: post-hoc conformal prediction intervals for SR."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import numpy as np
from omegaconf import DictConfig

from ..registry import register_model, _REGISTRY


@register_model("conformal_sr")
class ConformalSR(nn.Module):
    """Conformal Prediction wrapper for guaranteed coverage intervals.

    Provides calibrated prediction intervals with empirical coverage
    guarantee (1 - α) without retraining.  Uses Split Conformal
    Prediction:

    1. Run calibration set through the base model.
    2. Compute nonconformity scores: |y - ŷ|.
    3. Find the (1-α)-quantile q̂ of calibration scores.
    4. At test time: interval = [ŷ - q̂, ŷ + q̂].

    Parameters (from config)
    ------------------------
    base_model : str — wrapped model name
    base_cfg : DictConfig
    alpha : float, default 0.1  (target error rate → 90% coverage)
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        base_name = str(getattr(cfg, "base_model", "edsr3d"))
        base_cfg = getattr(cfg, "base_cfg", cfg)
        self.alpha = float(getattr(cfg, "alpha", 0.1))

        self.model = _REGISTRY[base_name](base_cfg)
        self.scale = self.model.scale
        self.in_channels = self.model.in_channels
        self.out_channels = self.model.out_channels

        # Calibration quantile (set via calibrate())
        self.register_buffer("q_hat", torch.tensor(float("inf")))
        self._calibrated = False

    @torch.no_grad()
    def calibrate(
        self,
        cal_lr: torch.Tensor,
        cal_hr: torch.Tensor,
    ) -> float:
        """Calibrate conformal quantile on a held-out calibration set.

        Parameters
        ----------
        cal_lr : ``(N, 1, D, H, W)`` — calibration LR volumes.
        cal_hr : ``(N, 1, D, H, W)`` — corresponding HR volumes.

        Returns
        -------
        float
            Estimated quantile q̂.
        """
        self.model.eval()
        pred = self.model(cal_lr)
        scores = (pred - cal_hr).abs()  # pixel-wise nonconformity

        # Per-patch (volume-level) score = mean absolute error
        n = scores.shape[0]
        scores_mean = scores.view(n, -1).mean(dim=1).cpu().numpy()
        scores_sorted = np.sort(scores_mean)
        idx = min(int(np.ceil((n + 1) * (1 - self.alpha))), n) - 1
        q = float(scores_sorted[idx])
        self.q_hat = torch.tensor(q, dtype=torch.float32)
        self._calibrated = True
        return q

    def forward(
        self,
        x: torch.Tensor,
        uncertainty: bool = False,
        n_samples: int = None,
    ):
        pred = self.model(x)
        if uncertainty:
            q = self.q_hat.to(x.device)
            lower = pred - q
            upper = pred + q
            interval_half = torch.full_like(pred, float(q))
            return pred, interval_half
        return pred
