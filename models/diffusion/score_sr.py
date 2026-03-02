"""ScoreSR3D: NCSN++ score network + Langevin dynamics for 3-D SR."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from .ddpm_sr3d import UNet3DDDPM, TimeEmbedding
from ..registry import register_model


@register_model("score_sr3d")
class ScoreSR3D(Base3DSRModel):
    """Score-based (NCSN++) SR model for 3-D medical volumes.

    The score network is an annealed Langevin dynamics model conditioned
    on the LR volume.  During training, the denoising score matching
    objective is minimised across a geometric noise schedule.

    During inference, Predictor-Corrector (PC) sampling is performed:
    1. Reverse SDE (predictor) steps.
    2. Langevin MCMC corrector steps.

    Parameters (from config)
    ------------------------
    features : int, default 32
    time_dim : int, default 128
    num_scales : int, default 10  (noise annealing levels)
    sigma_min : float, default 0.01
    sigma_max : float, default 50.0
    num_corrector_steps : int, default 1
    snr : float, default 0.16
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 32))
        td = int(getattr(cfg, "time_dim", 128))
        self.L = int(getattr(cfg, "num_scales", 10))
        self.sigma_min = float(getattr(cfg, "sigma_min", 0.01))
        self.sigma_max = float(getattr(cfg, "sigma_max", 50.0))
        self.n_corrector = int(getattr(cfg, "num_corrector_steps", 1))
        self.snr = float(getattr(cfg, "snr", 0.16))

        self.score_net = UNet3DDDPM(self.out_channels, self.in_channels, f, td)

        # Geometric noise schedule
        sigmas = torch.exp(
            torch.linspace(math.log(self.sigma_max), math.log(self.sigma_min), self.L)
        )
        self.register_buffer("sigmas", sigmas)

    def _score(
        self,
        x: torch.Tensor,
        cond: torch.Tensor,
        sigma: torch.Tensor,
    ) -> torch.Tensor:
        """Estimate score ∇_x log p(x|sigma)."""
        t = torch.ones(x.shape[0], device=x.device, dtype=torch.long) * sigma.long()
        eps = self.score_net(x, cond, t)
        return -eps / sigma[:, None, None, None, None]

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Langevin dynamics sampling conditioned on LR."""
        sd, sh, sw = self.scale
        B, C, D, H, W = x.shape
        cond = F.interpolate(
            x, size=(D * sd, H * sh, W * sw),
            mode="trilinear", align_corners=False
        )

        x_t = cond + self.sigma_max * torch.randn_like(cond)

        for i, sigma in enumerate(self.sigmas):
            sigma_batch = sigma.expand(B)
            alpha = self.snr ** 2 * sigma ** 2

            # Predictor (gradient step)
            score = self._score(x_t, cond, sigma_batch)
            x_t = x_t + alpha * score + (2 * alpha).sqrt() * torch.randn_like(x_t)

            # Corrector (Langevin MCMC)
            for _ in range(self.n_corrector):
                score = self._score(x_t, cond, sigma_batch)
                grad_norm = score.flatten(1).norm(dim=1).mean()
                noise_norm = (
                    torch.randn_like(x_t).flatten(1).norm(dim=1).mean()
                )
                step = (self.snr * noise_norm / (grad_norm + 1e-8)) ** 2
                x_t = x_t + step * score + (2 * step).sqrt() * torch.randn_like(x_t)

        return x_t
