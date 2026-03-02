"""DeepEnsembleSR: train K independent models; ensemble mean + variance."""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
from omegaconf import DictConfig, OmegaConf

from ..registry import register_model, _REGISTRY


@register_model("deep_ensemble_sr")
class DeepEnsembleSR(nn.Module):
    """Deep Ensemble for medical SR uncertainty estimation.

    Trains K independent models with different random initialisations.
    The predictive uncertainty is estimated from the disagreement between
    ensemble members:

        mean(x) = (1/K) Σ f_k(x)
        var(x)  = (1/K) Σ (f_k(x) - mean)²

    Parameters (from config)
    ------------------------
    base_model : str — name of the base model
    base_cfg : DictConfig — config for each member
    num_members : int, default 5
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        base_name = str(getattr(cfg, "base_model", "edsr3d"))
        base_cfg = getattr(cfg, "base_cfg", cfg)
        K = int(getattr(cfg, "num_members", 5))

        self.members = nn.ModuleList([
            _REGISTRY[base_name](base_cfg) for _ in range(K)
        ])
        self.scale = self.members[0].scale
        self.in_channels = self.members[0].in_channels
        self.out_channels = self.members[0].out_channels

    def forward(
        self,
        x: torch.Tensor,
        uncertainty: bool = False,
        n_samples: int = None,
    ):
        preds = torch.stack([m(x) for m in self.members], dim=0)
        mean = preds.mean(0)
        if uncertainty:
            var = preds.var(0)
            return mean, var
        return mean
