"""MCDropoutSR: MC-Dropout wrapper around any Base3DSRModel."""
from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..registry import build_model, register_model


@register_model("mc_dropout_sr")
class MCDropoutSR(nn.Module):
    """Wraps any registered 3-D SR model for MC-Dropout inference.

    At inference with ``uncertainty=True``, runs ``n_samples`` stochastic
    forward passes (dropout enabled) and returns ``(mean, variance)`` maps.

    At training, dropout is applied during the forward pass as normal;
    uncertainty is used via NLL loss with predicted mean + variance.

    Parameters (from config)
    ------------------------
    base_model : str  — name of the wrapped model in the registry
    base_cfg : DictConfig — config for the base model
    n_samples : int, default 16
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        base_name = str(getattr(cfg, "base_model", "edsr3d"))
        base_cfg = getattr(cfg, "base_cfg", cfg)
        self.n_samples = int(getattr(cfg, "n_samples", 16))

        # Ensure dropout_p > 0 in base config
        if float(getattr(base_cfg, "dropout_p", 0.0)) == 0.0:
            from omegaconf import OmegaConf
            base_cfg = OmegaConf.merge(base_cfg, {"dropout_p": 0.1})

        self.base_cfg = base_cfg
        from ..registry import _REGISTRY
        self.model: Base3DSRModel = _REGISTRY[base_name](base_cfg)

        # Expose scale from base
        self.scale = self.model.scale
        self.in_channels = self.model.in_channels
        self.out_channels = self.model.out_channels

    def forward(
        self,
        x: torch.Tensor,
        uncertainty: bool = False,
        n_samples: int = None,
    ):
        if n_samples is None:
            n_samples = self.n_samples
        if uncertainty:
            return self.model.forward(x, uncertainty=True, n_samples=n_samples)
        return self.model.forward(x, uncertainty=False)
