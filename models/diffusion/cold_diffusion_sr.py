"""ColdDiffusionSR: blur-based reverse diffusion (known degradation operator)."""
from __future__ import annotations

import math
from typing import Callable, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from .ddpm_sr3d import UNet3DDDPM, TimeEmbedding
from ..registry import register_model


@register_model("cold_diffusion_sr")
class ColdDiffusionSR(Base3DSRModel):
    """Cold Diffusion SR (Bansal et al., 2022) for medical imaging.

    Unlike standard DDPM (Gaussian noise diffusion), cold diffusion uses
    a *deterministic* degradation operator — here, PSF blurring + down-
    sampling — as the forward process.  The reverse process learns to
    remove the known degradation:

        x_t = D^t(x_0)    (apply degradation t times)
        x_{t-1} = R_θ(x_t, t)   (learned restoration)

    This is more appropriate for medical imaging where the PSF is known
    and the degradation is deterministic, not stochastic Gaussian noise.

    Parameters (from config)
    ------------------------
    features : int, default 32
    time_dim : int, default 128
    num_timesteps : int, default 10
    blur_sigma_max : float, default 5.0
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 32))
        td = int(getattr(cfg, "time_dim", 128))
        self.T = int(getattr(cfg, "num_timesteps", 10))
        self.sigma_max = float(getattr(cfg, "blur_sigma_max", 5.0))

        self.restore_net = UNet3DDDPM(self.out_channels, self.in_channels, f, td)

        # Build progressive blur schedule
        sigmas = torch.linspace(0, self.sigma_max, self.T + 1)
        self.register_buffer("sigmas", sigmas)

    def _degrade(self, x: torch.Tensor, t: int) -> torch.Tensor:
        """Apply Gaussian blur of sigma=sigmas[t] to x."""
        sigma = float(self.sigmas[t])
        if sigma < 0.1:
            return x
        ks = max(3, int(2 * math.ceil(3 * sigma) + 1))
        if ks % 2 == 0:
            ks += 1
        half = ks // 2
        kernel_1d = torch.exp(-torch.arange(-half, half + 1, device=x.device).float() ** 2
                               / (2 * sigma ** 2))
        kernel_1d = kernel_1d / kernel_1d.sum()
        B, C, D, H, W = x.shape
        # Separable 3-D blur
        k = kernel_1d.view(1, 1, 1, 1, -1).expand(C, 1, 1, 1, ks)
        x = F.conv3d(x, k, padding=(0, 0, half), groups=C)
        k = kernel_1d.view(1, 1, 1, -1, 1).expand(C, 1, 1, ks, 1)
        x = F.conv3d(x, k, padding=(0, half, 0), groups=C)
        k = kernel_1d.view(1, 1, -1, 1, 1).expand(C, 1, ks, 1, 1)
        x = F.conv3d(x, k, padding=(half, 0, 0), groups=C)
        return x

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Reverse diffusion: iteratively remove blur starting from x_T."""
        sd, sh, sw = self.scale
        B, C, D, H, W = x.shape

        # Upsample LR as the starting degraded image (x_T)
        cond = F.interpolate(
            x, size=(D * sd, H * sh, W * sw),
            mode="trilinear", align_corners=False
        )
        x_t = self._degrade(cond, self.T)

        for t in reversed(range(1, self.T + 1)):
            t_batch = torch.full((B,), t, device=x.device, dtype=torch.long)
            x0_pred = self.restore_net(x_t, cond, t_batch)
            # Redegrade x0_pred to time t-1
            x_t = self._degrade(x0_pred, t - 1)

        return x_t
