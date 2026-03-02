"""Standard PSNR-oriented trainer."""
from __future__ import annotations

from typing import Dict

import torch
from torch.cuda.amp import autocast
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from losses.composite import build_losses
from .base_trainer import BaseTrainer


class PSNRTrainer(BaseTrainer):
    """Trainer optimising pixel-fidelity losses (L1/L2/Charbonnier + SSIM).

    This is the default trainer for all 3-D CNN and transformer models.
    No adversarial loss is used — medical SR must prioritise fidelity.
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

        with autocast(enabled=self.amp):
            pred = self.model(lr)
            if isinstance(pred, tuple):
                pred = pred[0]
            total, log = self.loss_fn(pred, hr, lr=lr)

        log["total"] = total
        return log
