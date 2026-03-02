"""GAN trainer with alternating G/D steps, gradient penalty, and hallucination monitoring."""
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.cuda.amp import autocast
from torch.optim import AdamW
from omegaconf import DictConfig

from .base_trainer import BaseTrainer
from models.gan.hallucination_detector import hallucination_score


class GANTrainer(BaseTrainer):
    """Trainer for GAN-based 3-D SR models.

    Extends :class:`BaseTrainer` with:

    - Separate generator and discriminator optimisers.
    - Alternating G/D update steps.
    - Non-saturating GAN loss (generator) + hinge loss (discriminator).
    - Optional gradient penalty (R1) on the discriminator.
    - Hallucination score logged every ``hall_check_every`` epochs.

    Parameters
    ----------
    model:
        A GAN SR model with ``discriminate(x)`` method
        (e.g. :class:`MedicalGANSR` or :class:`VolumetricGANSR`).
    cfg : OmegaConf config with ``train.gan`` sub-section:
        - ``adv_weight`` (float, default 0.01)  — GAN loss weight for G.
        - ``pixel_weight`` (float, default 1.0) — L1 reconstruction weight.
        - ``d_lr`` (float, default 1e-4)        — discriminator LR.
        - ``g_lr`` (float, default 2e-4)        — generator LR.
        - ``r1_weight`` (float, default 10.0)   — R1 gradient penalty weight.
        - ``d_steps`` (int, default 1)          — D updates per G update.
        - ``hall_check_every`` (int, default 5) — hallucination check interval.
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: DictConfig,
        train_loader,
        val_loader=None,
    ) -> None:
        super().__init__(model, cfg, train_loader, val_loader)

        gan_cfg = getattr(cfg.train, "gan", None)
        self.adv_w = float(getattr(gan_cfg, "adv_weight", 0.01)) if gan_cfg else 0.01
        self.pix_w = float(getattr(gan_cfg, "pixel_weight", 1.0)) if gan_cfg else 1.0
        self.r1_w = float(getattr(gan_cfg, "r1_weight", 10.0)) if gan_cfg else 10.0
        self.d_steps = int(getattr(gan_cfg, "d_steps", 1)) if gan_cfg else 1
        self.hall_every = int(getattr(gan_cfg, "hall_check_every", 5)) if gan_cfg else 5

        d_lr = float(getattr(gan_cfg, "d_lr", 1e-4)) if gan_cfg else 1e-4
        g_lr = float(getattr(gan_cfg, "g_lr", 2e-4)) if gan_cfg else 2e-4

        # Separate optimisers for G and D
        self.optimizer = AdamW(
            self.model.parameters(), lr=g_lr, betas=(0.9, 0.999), weight_decay=1e-4
        )
        self.d_optimizer = AdamW(
            list(self.model.patch_disc.parameters()) +
            (list(self.model.freq_disc.parameters())
             if hasattr(self.model, "freq_disc")
             and not isinstance(self.model.freq_disc, nn.Identity)
             else []),
            lr=d_lr,
            betas=(0.9, 0.999),
            weight_decay=1e-4,
        )

        self._d_step_count = 0

    # ------------------------------------------------------------------
    # Discriminator losses
    # ------------------------------------------------------------------

    def _hinge_d_loss(
        self,
        real_logit: torch.Tensor,
        fake_logit: torch.Tensor,
    ) -> torch.Tensor:
        """Hinge discriminator loss."""
        return (
            F.relu(1.0 - real_logit).mean() +
            F.relu(1.0 + fake_logit).mean()
        )

    def _r1_penalty(
        self,
        real: torch.Tensor,
        real_logit: torch.Tensor,
    ) -> torch.Tensor:
        """R1 gradient penalty on real samples."""
        grad = torch.autograd.grad(
            outputs=real_logit.sum(),
            inputs=real,
            create_graph=True,
            retain_graph=True,
        )[0]
        return grad.pow(2).reshape(real.shape[0], -1).sum(dim=1).mean()

    # ------------------------------------------------------------------
    # Generator GAN loss
    # ------------------------------------------------------------------

    def _gen_adv_loss(self, fake_logit: torch.Tensor) -> torch.Tensor:
        """Non-saturating generator loss: -E[D(G(x))]."""
        return -fake_logit.mean()

    # ------------------------------------------------------------------
    # Train step
    # ------------------------------------------------------------------

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        lr = batch["lr"]
        hr = batch["hr"]

        # ------ Discriminator update ------
        d_loss_val = 0.0
        for _ in range(self.d_steps):
            with autocast(enabled=self.amp):
                sr = self.model.forward_features(lr).detach()
                real_p, real_f = self.model.discriminate(hr)
                fake_p, fake_f = self.model.discriminate(sr)
                d_loss = self._hinge_d_loss(real_p, fake_p)
                if real_f is not None and fake_f is not None:
                    d_loss = d_loss + self._hinge_d_loss(real_f, fake_f)

                if self.r1_w > 0:
                    hr_r1 = hr.requires_grad_(True)
                    real_p_r1, _ = self.model.discriminate(hr_r1)
                    r1 = self._r1_penalty(hr_r1, real_p_r1)
                    d_loss = d_loss + (self.r1_w / 2) * r1

            self.d_optimizer.zero_grad()
            self.scaler.scale(d_loss).backward()
            self.scaler.step(self.d_optimizer)
            self.scaler.update()
            d_loss_val += float(d_loss.detach())

        # ------ Generator update ------
        with autocast(enabled=self.amp):
            sr = self.model.forward_features(lr)
            fake_p, fake_f = self.model.discriminate(sr)

            pix_loss = F.l1_loss(sr, hr)
            adv_loss = self._gen_adv_loss(fake_p)
            if fake_f is not None:
                adv_loss = adv_loss + self._gen_adv_loss(fake_f)

            g_loss = self.pix_w * pix_loss + self.adv_w * adv_loss

        return {
            "total": g_loss,
            "pixel": float(pix_loss.detach()),
            "adv": float(adv_loss.detach()),
            "d_loss": d_loss_val / max(1, self.d_steps),
        }

    # ------------------------------------------------------------------
    # Hallucination monitoring
    # ------------------------------------------------------------------

    def train(self) -> None:
        for epoch in range(self.start_epoch, self.epochs):
            self.model.train()
            self.optimizer.zero_grad()
            epoch_losses: Dict[str, float] = {}

            for i, batch in enumerate(self.train_loader):
                batch = {
                    k: v.to(self.device) if isinstance(v, torch.Tensor) else v
                    for k, v in batch.items()
                }
                loss_dict = self.train_step(batch)

                total = loss_dict.get("total")
                if isinstance(total, torch.Tensor):
                    self.scaler.scale(total / self.grad_accum).backward()

                for k, v in loss_dict.items():
                    fv = float(v) if isinstance(v, torch.Tensor) else v
                    epoch_losses[k] = epoch_losses.get(k, 0.0) + fv

                if (i + 1) % self.grad_accum == 0:
                    self.scaler.unscale_(self.optimizer)
                    nn.utils.clip_grad_norm_(
                        self.model.parameters(), self.clip_norm
                    )
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                    self.optimizer.zero_grad()
                    self.global_step += 1

            self.scheduler.step()

            if (epoch + 1) % self.hall_every == 0 and self.val_loader:
                hall = self._check_hallucinations()
                self.logger.log_epoch(epoch, {"hallucination_score": hall})
                if hall > 0.3:
                    import warnings
                    warnings.warn(
                        f"[Epoch {epoch}] High hallucination score: {hall:.3f}. "
                        "Consider reducing adv_weight or increasing pixel_weight.",
                        RuntimeWarning,
                        stacklevel=2,
                    )

            if (epoch + 1) % self.val_every == 0 and self.val_loader:
                metrics = self.validate()
                self.logger.log_epoch(epoch, metrics)
                psnr = metrics.get("psnr", 0.0)
                if psnr > self.best_psnr:
                    self.best_psnr = psnr
                    self.save_checkpoint(epoch, tag="best")

            if (epoch + 1) % self.save_every == 0:
                self.save_checkpoint(epoch)

    @torch.no_grad()
    def _check_hallucinations(self) -> float:
        """Run hallucination check on one validation batch."""
        self.model.eval()
        batch = next(iter(self.val_loader))
        lr = batch["lr"].to(self.device)
        sr = self.model.forward_features(lr)

        lr_up = F.interpolate(
            lr, size=sr.shape[-3:], mode="trilinear", align_corners=False
        )
        score = hallucination_score(sr, lr_up, threshold=0.15)
        self.model.train()
        return score
