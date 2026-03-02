"""Self-supervised trainer: Blind-Spot / Noise2Void style."""
from __future__ import annotations

from typing import Dict

import torch
import torch.nn.functional as F
from torch.cuda.amp import autocast
from omegaconf import DictConfig
from torch.utils.data import DataLoader

from .base_trainer import BaseTrainer


class SelfSupervisedTrainer(BaseTrainer):
    """Self-supervised denoising trainer (Noise2Void / blind-spot).

    Enables training without paired clean/noisy data.  Uses masking to
    blind the network to the centre pixel of each receptive field:

    1. Sample random mask positions in the patch.
    2. Replace masked pixel values with random neighbours.
    3. Train the network to predict the original masked values.

    This exploits the assumption that noise is spatially uncorrelated.

    Parameters (from config)
    ------------------------
    mask_fraction : float, default 0.02  (2% of voxels masked)
    """

    def __init__(
        self,
        model: torch.nn.Module,
        cfg: DictConfig,
        train_loader: DataLoader,
        val_loader=None,
    ) -> None:
        super().__init__(model, cfg, train_loader, val_loader)
        self.mask_fraction = float(
            getattr(cfg.train, "mask_fraction", 0.02)
        )

    def _blind_spot_mask(self, x: torch.Tensor):
        """Generate blind-spot mask and masked input."""
        B, C, D, H, W = x.shape
        n_mask = max(1, int(D * H * W * self.mask_fraction))
        mask = torch.zeros(B, C, D, H, W, device=x.device, dtype=torch.bool)

        x_masked = x.clone()
        for b in range(B):
            indices = torch.randperm(D * H * W, device=x.device)[:n_mask]
            dz = indices // (H * W)
            dy = (indices % (H * W)) // W
            dx = indices % W
            mask[b, :, dz, dy, dx] = True

            # Replace with random neighbour
            d_off = torch.randint(-2, 3, (n_mask,), device=x.device)
            h_off = torch.randint(-2, 3, (n_mask,), device=x.device)
            w_off = torch.randint(-2, 3, (n_mask,), device=x.device)
            nz = (dz + d_off).clamp(0, D - 1)
            ny = (dy + h_off).clamp(0, H - 1)
            nx = (dx + w_off).clamp(0, W - 1)
            x_masked[b, :, dz, dy, dx] = x[b, :, nz, ny, nx]

        return x_masked, mask

    def train_step(self, batch: Dict) -> Dict:
        # Self-supervised: use noisy LR as both input and target
        noisy = batch["lr"]

        with autocast(enabled=self.amp):
            x_masked, mask = self._blind_spot_mask(noisy)
            pred = self.model(x_masked)
            if isinstance(pred, tuple):
                pred = pred[0]

            # Only compute loss at masked positions
            loss = F.mse_loss(pred[mask], noisy[mask])

        return {"total": loss, "n2v": float(loss)}
