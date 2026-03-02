"""Uncertainty-aware losses: NLL and Laplace for probabilistic SR."""
from __future__ import annotations

import torch
import torch.nn as nn
import math


class NLLLoss(nn.Module):
    """Negative log-likelihood for Gaussian predictive distribution.

    Used when the model outputs (mean, log_var):
        NLL = 0.5 * (log_var + (target - mean)² / exp(log_var))

    Parameters
    ----------
    min_variance:
        Clamp predicted variance from below to avoid numerical issues.
    """

    def __init__(self, min_variance: float = 1e-6) -> None:
        super().__init__()
        self.min_var = min_variance

    def forward(
        self,
        mean: torch.Tensor,
        log_var: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        var = torch.clamp(torch.exp(log_var), min=self.min_var)
        nll = 0.5 * (log_var + (target - mean) ** 2 / var)
        return nll.mean()


class LaplaceLoss(nn.Module):
    """Negative log-likelihood under a Laplace distribution.

    NLL = log(2b) + |target - mean| / b
    where b = exp(log_b) is the predicted scale parameter.
    """

    def forward(
        self,
        mean: torch.Tensor,
        log_b: torch.Tensor,
        target: torch.Tensor,
    ) -> torch.Tensor:
        b = torch.exp(log_b).clamp(min=1e-6)
        return (log_b + (target - mean).abs() / b + math.log(2)).mean()
