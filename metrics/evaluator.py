"""Multi-metric evaluator for 3-D SR models."""
from __future__ import annotations

from typing import Dict, List, Optional

import torch

from .psnr_3d import psnr_3d
from .ssim_3d import ssim_3d_metric
from .nrmse import nrmse
from .hfen import hfen
from .snr_3d import snr_3d


class Evaluator:
    """Accumulates and reports multiple metrics over an evaluation set.

    Parameters
    ----------
    metrics:
        List of metric names to compute.  Supported:
        ``"psnr"``, ``"ssim"``, ``"nrmse"``, ``"hfen"``, ``"snr"``.
    data_range:
        Peak signal value for PSNR/SSIM.
    """

    def __init__(
        self,
        metrics: List[str] = ("psnr", "ssim", "nrmse", "hfen"),
        data_range: float = 1.0,
    ) -> None:
        self.metrics = list(metrics)
        self.data_range = data_range
        self._reset()

    def _reset(self) -> None:
        self._sums: Dict[str, float] = {m: 0.0 for m in self.metrics}
        self._counts: Dict[str, int] = {m: 0 for m in self.metrics}

    def update(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
    ) -> Dict[str, float]:
        """Compute metrics for one batch and accumulate."""
        results = {}

        if "psnr" in self.metrics:
            v = psnr_3d(pred, target, self.data_range)
            results["psnr"] = v
            self._sums["psnr"] += v
            self._counts["psnr"] += 1

        if "ssim" in self.metrics:
            v = ssim_3d_metric(pred, target, data_range=self.data_range)
            results["ssim"] = v
            self._sums["ssim"] += v
            self._counts["ssim"] += 1

        if "nrmse" in self.metrics:
            v = nrmse(pred, target)
            results["nrmse"] = v
            self._sums["nrmse"] += v
            self._counts["nrmse"] += 1

        if "hfen" in self.metrics:
            v = hfen(pred, target)
            results["hfen"] = v
            self._sums["hfen"] += v
            self._counts["hfen"] += 1

        if "snr" in self.metrics:
            v = snr_3d(pred)
            results["snr"] = v
            self._sums["snr"] += v
            self._counts["snr"] += 1

        return results

    def summary(self) -> Dict[str, float]:
        """Return averaged metrics over all accumulated batches."""
        return {
            m: self._sums[m] / max(1, self._counts[m])
            for m in self.metrics
        }

    def reset(self) -> None:
        self._reset()

    def __repr__(self) -> str:
        s = self.summary()
        parts = [f"{k}={v:.4f}" for k, v in s.items()]
        return "Evaluator(" + ", ".join(parts) + ")"
