"""Diffusion / Score-based model trainer."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from .base_trainer import BaseTrainer


class DiffusionTrainer(BaseTrainer):
    """Trainer for DDPM_SR3D and ScoreSR3D models.

    Training objective: predict the noise ε added at time step t.

        L = ‖ε - ε_θ(x_t, cond, t)‖²

    The conditioning is the LR volume (trilinearly upsampled).
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cfg: DictConfig,
        train_loader: DataLoader,
        val_loader=None,
    ) -> None:
        super().__init__(model, cfg, train_loader, val_loader)

    def train_step(self, batch: Dict) -> Dict:
        lr = batch["lr"]
        hr = batch["hr"]
        B = hr.shape[0]

        with autocast(enabled=self.amp):
            # Sample random time steps
            t = torch.randint(0, self.model.T, (B,), device=self.device)

            # Add noise to HR (q_sample)
            x_t, noise = self.model.q_sample(hr, t)

            # Conditional upsampling of LR
            sd, sh, sw = self.model.scale
            D, H, W = lr.shape[-3:]
            cond = F.interpolate(
                lr, size=(D * sd, H * sh, W * sw),
                mode="trilinear", align_corners=False
            )

            # Predict noise
            eps_pred = self.model.net(x_t, cond, t)
            loss = F.mse_loss(eps_pred, noise)

        return {"total": loss, "noise_pred": float(loss)}
