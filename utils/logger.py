"""Unified logger: rich console + WandB + TensorBoard."""
from __future__ import annotations

from typing import Any, Dict, Optional

from omegaconf import DictConfig, OmegaConf

try:
    from rich.console import Console
    from rich.table import Table
    _RICH = True
except ImportError:
    _RICH = False

try:
    import wandb
    _WANDB = True
except ImportError:
    _WANDB = False

try:
    from torch.utils.tensorboard import SummaryWriter
    _TB = True
except ImportError:
    _TB = False


class Logger:
    """Unified logging backend.

    Parameters
    ----------
    cfg : OmegaConf config.  Reads ``cfg.logging`` if present.
    """

    def __init__(self, cfg: DictConfig) -> None:
        log_cfg = getattr(cfg, "logging", {})
        self.use_wandb = _WANDB and bool(getattr(log_cfg, "wandb", False))
        self.use_tb = _TB and bool(getattr(log_cfg, "tensorboard", True))
        self.console = Console() if _RICH else None

        if self.use_wandb:
            wandb.init(
                project=str(getattr(log_cfg, "project", "medical-sisr")),
                config=OmegaConf.to_container(cfg, resolve=True),
            )

        tb_dir = str(getattr(log_cfg, "tb_dir", "runs"))
        self.writer = SummaryWriter(tb_dir) if self.use_tb else None

    def log_step(
        self,
        epoch: int,
        step: int,
        loss_dict: Dict[str, float],
    ) -> None:
        msg = f"[Epoch {epoch}][Step {step}] " + " | ".join(
            f"{k}={v:.4f}" for k, v in loss_dict.items()
        )
        if self.console:
            self.console.print(msg, style="cyan")
        else:
            print(msg)

        if self.use_tb and self.writer:
            for k, v in loss_dict.items():
                self.writer.add_scalar(f"train/{k}", v, step)

        if self.use_wandb:
            wandb.log({"train/" + k: v for k, v in loss_dict.items()}, step=step)

    def log_epoch(
        self,
        epoch: int,
        metrics: Dict[str, float],
    ) -> None:
        header = f"[Epoch {epoch}] Validation"
        parts = " | ".join(f"{k}={v:.4f}" for k, v in metrics.items())
        if self.console:
            self.console.print(f"{header}: {parts}", style="green bold")
        else:
            print(f"{header}: {parts}")

        if self.use_tb and self.writer:
            for k, v in metrics.items():
                self.writer.add_scalar(f"val/{k}", v, epoch)

        if self.use_wandb:
            wandb.log({"val/" + k: v for k, v in metrics.items()}, step=epoch)

    def close(self) -> None:
        if self.writer:
            self.writer.close()
        if self.use_wandb:
            wandb.finish()
