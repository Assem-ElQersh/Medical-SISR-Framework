"""UnrolledSR3D: Learned HQS unrolling with per-stage ProxNet."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import ResBlock3D
from ..registry import register_model


class ProxNet3D(nn.Module):
    """Small 3-D CNN acting as a proximal operator."""

    def __init__(self, channels: int, num_layers: int = 5, features: int = 32) -> None:
        super().__init__()
        layers = [nn.Conv3d(channels, features, 3, padding=1), nn.ReLU(inplace=True)]
        for _ in range(num_layers - 2):
            layers += [ResBlock3D(features, res_scale=0.1)]
        layers.append(nn.Conv3d(features, channels, 3, padding=1))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.net(x)


@register_model("unrolled_sr3d")
class UnrolledSR3D(Base3DSRModel):
    """3-D Unrolled SR (learned HQS).

    Unrolls K stages of the HQS algorithm where each stage contains:

    1. **Data-fidelity step** (gradient descent on ‖A(x)−y‖²):
       ``x ← x − α·Aᵀ(A(x) − y)``
    2. **Proximal step** (denoising prior):
       ``x ← ProxNet(x)``

    Step sizes ``α`` and regularisation ``μ`` are learned per stage.

    Parameters (from config)
    ------------------------
    num_stages : int, default 8
    prox_layers : int, default 5
    prox_features : int, default 32
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        K = int(getattr(cfg, "num_stages", 8))
        pl = int(getattr(cfg, "prox_layers", 5))
        pf = int(getattr(cfg, "prox_features", 32))

        self.proxnets = nn.ModuleList([
            ProxNet3D(self.in_channels, pl, pf) for _ in range(K)
        ])
        self.alpha = nn.Parameter(torch.ones(K) * 0.01)  # data fidelity step sizes
        self.num_stages = K

    def _downsample(self, x: torch.Tensor) -> torch.Tensor:
        sd, sh, sw = self.scale
        return F.avg_pool3d(x, kernel_size=(sd, sh, sw), stride=(sd, sh, sw))

    def _upsample(self, x: torch.Tensor, size: tuple) -> torch.Tensor:
        return F.interpolate(x, size=size, mode="trilinear", align_corners=False)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        sd, sh, sw = self.scale
        B, C, D, H, W = x.shape
        hr_size = (D * sd, H * sh, W * sw)

        # Initialise with trilinear upsampling
        z = F.interpolate(x, size=hr_size, mode="trilinear", align_corners=False)

        for i in range(self.num_stages):
            # Data-fidelity gradient: Aᵀ(A(z) - y_lr)
            Az = self._downsample(z)
            residual = Az - x
            grad = self._upsample(residual, hr_size)
            z = z - self.alpha[i].abs() * grad

            # Proximal step
            z = self.proxnets[i](z)

        return z
