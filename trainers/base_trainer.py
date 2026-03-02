"""Base trainer with AMP, gradient accumulation, and checkpointing."""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch
import torch.nn as nn
from torch.cuda.amp import GradScaler, autocast
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, OneCycleLR
from torch.utils.data import DataLoader
from omegaconf import DictConfig

from metrics.evaluator import Evaluator
from utils.logger import Logger


class BaseTrainer:
    """Base trainer for all Medical SISR models.

    Handles:
    - Automatic mixed precision (AMP) via torch.cuda.amp
    - Gradient accumulation (mandatory for 3-D models on 4GB VRAM)
    - Checkpointing (save/resume)
    - Learning rate scheduling
    - Validation loop
    - Logging (rich + wandb/tensorboard via :class:`Logger`)

    Parameters
    ----------
    model : nn.Module — SR model.
    cfg : OmegaConf config with ``train``, ``model``, ``data`` sections.
    train_loader / val_loader : DataLoaders.
    """

    def __init__(
        self,
        model: nn.Module,
        cfg: DictConfig,
        train_loader: DataLoader,
        val_loader: Optional[DataLoader] = None,
    ) -> None:
        self.cfg = cfg
        self.model = model
        self.train_loader = train_loader
        self.val_loader = val_loader

        train_cfg = cfg.train
        self.epochs = int(getattr(train_cfg, "epochs", 100))
        self.lr = float(getattr(train_cfg, "lr", 2e-4))
        self.grad_accum = int(getattr(train_cfg, "grad_accum", 4))
        self.amp = bool(getattr(train_cfg, "amp", True))
        self.clip_norm = float(getattr(train_cfg, "clip_grad_norm", 1.0))
        self.save_every = int(getattr(train_cfg, "save_every", 10))
        self.val_every = int(getattr(train_cfg, "val_every", 5))
        self.log_interval = int(getattr(train_cfg, "log_interval", 100))

        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )
        self.model = self.model.to(self.device)

        self.optimizer = AdamW(
            self.model.parameters(), lr=self.lr, weight_decay=1e-4
        )
        self.scaler = GradScaler(enabled=self.amp)
        self.scheduler = self._build_scheduler(train_cfg)

        self.logger = Logger(cfg)
        self.evaluator = Evaluator(
            metrics=["psnr", "ssim", "nrmse", "hfen"]
        )

        self.start_epoch = 0
        self.global_step = 0
        self.best_psnr = -float("inf")

        self.ckpt_dir = Path(getattr(cfg, "checkpoint_dir", "checkpoints"))
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)

    def _build_scheduler(self, train_cfg: DictConfig):
        sched = str(getattr(train_cfg, "lr_scheduler", "cosine"))
        if sched == "cosine":
            return CosineAnnealingLR(self.optimizer, T_max=self.epochs)
        else:
            return CosineAnnealingLR(self.optimizer, T_max=self.epochs)

    # ------------------------------------------------------------------
    # Abstract: sub-classes override train_step
    # ------------------------------------------------------------------

    def train_step(self, batch: Dict[str, torch.Tensor]) -> Dict[str, float]:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Training loop
    # ------------------------------------------------------------------

    def train(self) -> None:
        for epoch in range(self.start_epoch, self.epochs):
            self.model.train()
            self.optimizer.zero_grad()
            epoch_losses = {}

            for i, batch in enumerate(self.train_loader):
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor)
                         else v for k, v in batch.items()}

                with autocast(enabled=self.amp):
                    loss_dict = self.train_step(batch)

                total_loss = loss_dict.get("total", list(loss_dict.values())[0])
                if isinstance(total_loss, torch.Tensor):
                    self.scaler.scale(total_loss / self.grad_accum).backward()
                else:
                    (total_loss / self.grad_accum).backward()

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

                if self.global_step % self.log_interval == 0:
                    n = max(1, len(self.train_loader))
                    avg = {k: v / n for k, v in epoch_losses.items()}
                    self.logger.log_step(epoch, self.global_step, avg)

            self.scheduler.step()

            if (epoch + 1) % self.val_every == 0 and self.val_loader:
                metrics = self.validate()
                self.logger.log_epoch(epoch, metrics)
                psnr = metrics.get("psnr", 0.0)
                if psnr > self.best_psnr:
                    self.best_psnr = psnr
                    self.save_checkpoint(epoch, tag="best")

            if (epoch + 1) % self.save_every == 0:
                self.save_checkpoint(epoch)

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    @torch.no_grad()
    def validate(self) -> Dict[str, float]:
        self.model.eval()
        self.evaluator.reset()
        for batch in self.val_loader:
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor)
                     else v for k, v in batch.items()}
            with autocast(enabled=self.amp):
                pred = self.model(batch["lr"])
            if isinstance(pred, tuple):
                pred = pred[0]
            self.evaluator.update(pred, batch["hr"])
        return self.evaluator.summary()

    # ------------------------------------------------------------------
    # Checkpointing
    # ------------------------------------------------------------------

    def save_checkpoint(self, epoch: int, tag: str = "") -> None:
        suffix = f"_epoch{epoch:04d}" + (f"_{tag}" if tag else "") + ".pt"
        path = self.ckpt_dir / (self.cfg.model.name + suffix)
        torch.save({
            "epoch": epoch,
            "model_state": self.model.state_dict(),
            "optimizer_state": self.optimizer.state_dict(),
            "scaler_state": self.scaler.state_dict(),
            "best_psnr": self.best_psnr,
            "global_step": self.global_step,
            "cfg": self.cfg,
        }, path)

    def load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.model.load_state_dict(ckpt["model_state"])
        self.optimizer.load_state_dict(ckpt["optimizer_state"])
        self.scaler.load_state_dict(ckpt["scaler_state"])
        self.start_epoch = ckpt["epoch"] + 1
        self.best_psnr = ckpt.get("best_psnr", -float("inf"))
        self.global_step = ckpt.get("global_step", 0)
