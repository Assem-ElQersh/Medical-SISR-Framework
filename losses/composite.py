"""Composite loss builder from OmegaConf config."""
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
from omegaconf import DictConfig

from .pixel_loss import L1Loss, L2Loss, CharbonnierLoss
from .ssim_loss import SSIMLoss, MSSSIMLoss
from .physics_loss import PhysicsLoss
from .kspace_loss import KSpaceLoss
from .uncertainty_loss import NLLLoss
from .edge_loss import EdgeAwareLoss, TotalVariationLoss


class CompositeLoss(nn.Module):
    """Weighted sum of multiple named loss terms.

    Parameters
    ----------
    losses:
        Dict mapping loss name → ``(module, weight)`` tuple.
    """

    def __init__(self, losses: Dict[str, Tuple[nn.Module, float]]) -> None:
        super().__init__()
        self._losses = losses
        self.loss_modules = nn.ModuleDict(
            {k: v[0] for k, v in losses.items()}
        )
        self.weights = {k: v[1] for k, v in losses.items()}

    def forward(
        self,
        pred: torch.Tensor,
        target: torch.Tensor,
        **kwargs,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute weighted total loss.

        Parameters
        ----------
        pred : SR output.
        target : HR ground truth.
        **kwargs : Extra keyword arguments forwarded to specific loss terms.
            - ``lr``: for physics loss
            - ``y_ksp``, ``mask``: for k-space loss
            - ``log_var``: for uncertainty NLL loss

        Returns
        -------
        total : weighted sum of losses.
        log : dict of individual (unweighted) loss values.
        """
        total = torch.zeros(1, device=pred.device)
        log = {}

        for name, (mod, w) in zip(self._losses.keys(),
                                   zip(self.loss_modules.values(),
                                       self.weights.values())):
            if name == "pixel":
                loss = mod(pred, target)
            elif name == "ssim":
                loss = mod(pred, target)
            elif name == "physics":
                lr = kwargs.get("lr")
                if lr is not None:
                    loss = mod(pred, lr, kwargs.get("psf"))
                else:
                    continue
            elif name == "kspace":
                y_ksp = kwargs.get("y_ksp")
                mask = kwargs.get("mask")
                if y_ksp is not None and mask is not None:
                    loss = mod(pred, y_ksp, mask)
                else:
                    continue
            elif name == "uncertainty":
                log_var = kwargs.get("log_var")
                if log_var is not None:
                    loss = mod(pred, log_var, target)
                else:
                    continue
            elif name == "edge":
                loss = mod(pred, target)
            elif name == "tv":
                loss = mod(pred)
            else:
                loss = mod(pred, target)

            log[name] = float(loss.detach())
            total = total + w * loss

        return total, log


def build_losses(cfg: DictConfig) -> CompositeLoss:
    """Build a :class:`CompositeLoss` from an OmegaConf losses config.

    Example config::

        losses:
          pixel:
            type: L1
            weight: 1.0
          ssim:
            weight: 0.1
          physics:
            type: kspace
            weight: 0.5

    Parameters
    ----------
    cfg:
        OmegaConf config with a ``losses`` key.
    """
    loss_cfg = cfg.losses
    losses: Dict[str, Tuple[nn.Module, float]] = {}

    for name, spec in loss_cfg.items():
        if spec is None:
            continue
        weight = float(getattr(spec, "weight", 1.0))
        loss_type = str(getattr(spec, "type", name)).lower()

        if name == "pixel":
            if loss_type in ("l1", "mae"):
                mod = L1Loss()
            elif loss_type in ("l2", "mse"):
                mod = L2Loss()
            elif loss_type in ("charbonnier", "charb"):
                mod = CharbonnierLoss()
            else:
                mod = L1Loss()

        elif name == "ssim":
            mod = SSIMLoss()

        elif name == "physics":
            if loss_type == "kspace":
                mod = KSpaceLoss()
            else:
                scale = list(getattr(cfg.model, "scale", [4, 1, 1]))
                mod = PhysicsLoss(tuple(scale))

        elif name == "kspace":
            mod = KSpaceLoss()

        elif name == "uncertainty":
            mod = NLLLoss()

        elif name == "edge":
            mod = EdgeAwareLoss()

        elif name == "tv":
            aniso = list(getattr(spec, "weight_aniso", [1.0, 1.0, 1.0]))
            mod = TotalVariationLoss(weight_aniso=tuple(aniso))

        else:
            mod = L1Loss()

        losses[name] = (mod, weight)

    return CompositeLoss(losses)
