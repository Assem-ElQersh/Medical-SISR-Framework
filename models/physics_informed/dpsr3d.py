"""DPSR3D: Deep Plug-and-Play SR with FFT HQS x-step + DnCNN prior."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..registry import register_model


class DnCNN3D(nn.Module):
    """3-D DnCNN denoiser used as the plug-and-play prior."""

    def __init__(self, channels: int = 1, depth: int = 17, features: int = 64) -> None:
        super().__init__()
        layers = [nn.Conv3d(channels, features, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(depth - 2):
            layers += [
                nn.Conv3d(features, features, 3, padding=1),
                nn.BatchNorm3d(features),
                nn.ReLU(inplace=True),
            ]
        layers.append(nn.Conv3d(features, channels, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x - self.net(x)  # residual denoising


@register_model("dpsr3d")
class DPSR3D(Base3DSRModel):
    """3-D Deep Plug-and-Play SR (DPSR).

    Solves::

        min_x  (1/2)‖PSF ⊛ D(x) − y‖² + λ·R(x)

    via HQS (Half Quadratic Splitting):

    - **x-step**: closed-form in frequency domain (FFT) using the known PSF.
    - **z-step**: proximal step via a learned DnCNN denoiser.

    The PSF is provided as a ``(1, 1, D, H, W)`` tensor in the config or
    defaults to a Gaussian PSF.

    Parameters (from config)
    ------------------------
    num_stages : int, default 8
    dncnn_depth : int, default 17
    dncnn_features : int, default 64
    lam : float, default 0.01  (noise-to-signal regularisation)
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        self.num_stages = int(getattr(cfg, "num_stages", 8))
        self.lam = float(getattr(cfg, "lam", 0.01))
        dncnn_d = int(getattr(cfg, "dncnn_depth", 17))
        dncnn_f = int(getattr(cfg, "dncnn_features", 64))

        self.denoiser = DnCNN3D(self.in_channels, dncnn_d, dncnn_f)
        # Learnable mu (step size) per stage
        self.mu = nn.Parameter(torch.ones(self.num_stages) * 0.5)

    def _fft_x_step(
        self,
        z: torch.Tensor,
        y_up: torch.Tensor,
        psf_fft: torch.Tensor,
        mu: float,
    ) -> torch.Tensor:
        """Closed-form x-step in frequency domain.

        x* = IFFT[ (PSF* · Y + μ·Z) / (|PSF|² + μ) ]
        """
        Z = torch.fft.fftn(z, dim=(-3, -2, -1))
        Y = torch.fft.fftn(y_up, dim=(-3, -2, -1))
        PSF_conj = psf_fft.conj()
        denom = psf_fft.abs().pow(2) + mu
        X = (PSF_conj * Y + mu * Z) / denom
        return torch.fft.ifftn(X, dim=(-3, -2, -1)).real

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        sd, sh, sw = self.scale
        B, C, D, H, W = x.shape
        # Trilinear upsample LR as initialisation
        x_up = F.interpolate(
            x,
            size=(D * sd, H * sh, W * sw),
            mode="trilinear",
            align_corners=False,
        )

        # Build default Gaussian PSF in frequency domain
        psf = self._default_psf(x_up.shape, x.device)
        psf_fft = torch.fft.fftn(psf, s=x_up.shape[-3:], dim=(-3, -2, -1))

        z = x_up.clone()
        for i in range(self.num_stages):
            mu_i = float(self.mu[i].abs())
            z = self._fft_x_step(z, x_up, psf_fft, mu_i)
            z = self.denoiser(z)

        return z

    def _default_psf(
        self, shape: tuple, device: torch.device
    ) -> torch.Tensor:
        """Create a small Gaussian PSF kernel as fallback."""
        D, H, W = shape[-3], shape[-2], shape[-1]
        from data.physics.psf_simulation import gaussian_psf_3d
        import numpy as np
        k = gaussian_psf_3d(sigma_z=2.0, sigma_xy=1.0, size=7)
        psf = torch.from_numpy(k)[None, None].to(device)
        # Pad to volume size for FFT
        pad = [
            (W - 7) // 2, W - 7 - (W - 7) // 2,
            (H - 7) // 2, H - 7 - (H - 7) // 2,
            (D - 7) // 2, D - 7 - (D - 7) // 2,
        ]
        return F.pad(psf, pad)
