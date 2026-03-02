"""Physics-constrained trainer."""
from __future__ import annotations

from typing import Dict, Optional

import torch
from torch.cuda.amp import autocast
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from losses.composite import build_losses
from .base_trainer import BaseTrainer


class PhysicsTrainer(BaseTrainer):
    """Trainer with physics-based forward model consistency losses.

    Extends :class:`PSNRTrainer` by:
    - Computing physics loss ‖A(SR) − LR‖² alongside pixel loss.
    - Optionally incorporating k-space data consistency for MRI.
    - Passing PSF tensors to the loss when available in the batch.
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cfg: DictConfig,
        train_loader: DataLoader,
        val_loader=None,
    ) -> None:
        super().__init__(model, cfg, train_loader, val_loader)
        self.loss_fn = build_losses(cfg)
        self.loss_fn = self.loss_fn.to(self.device)

    def train_step(self, batch: Dict) -> Dict:
        lr = batch["lr"]
        hr = batch["hr"]
        y_ksp = batch.get("y_ksp")
        mask = batch.get("mask")
        log_var = batch.get("log_var")

        kwargs = {"lr": lr}
        if y_ksp is not None:
            kwargs["y_ksp"] = y_ksp.to(self.device)
        if mask is not None:
            kwargs["mask"] = mask.to(self.device)
        if log_var is not None:
            kwargs["log_var"] = log_var.to(self.device)

        with autocast(enabled=self.amp):
            pred = self.model(lr)
            if isinstance(pred, tuple):
                pred = pred[0]
            total, log = self.loss_fn(pred, hr, **kwargs)

        log["total"] = total
        return log
