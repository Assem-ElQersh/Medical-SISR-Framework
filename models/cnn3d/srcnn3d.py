"""3-D SRCNN: trilinear pre-upsample + 3×Conv3d."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..registry import register_model


@register_model("srcnn3d")
class SRCNN3D(Base3DSRModel):
    """3-D extension of SRCNN (Dong et al., 2015).

    Architecture::

        Input (LR) → trilinear upsample → Conv3d(f1,9) → ReLU
                   → Conv3d(f2,1) → ReLU → Conv3d(1,5) → SR

    Parameters
    ----------
    cfg.features:
        Number of feature channels in the intermediate layers.
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 64))
        f2 = max(f // 4, 16)

        self.head = nn.Sequential(
            nn.Conv3d(self.in_channels, f, kernel_size=9, padding=4),
            nn.ReLU(inplace=True),
        )
        self.body = nn.Sequential(
            nn.Conv3d(f, f2, kernel_size=1),
            nn.ReLU(inplace=True),
        )
        self.tail = nn.Conv3d(f2, self.out_channels, kernel_size=5, padding=2)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        sd, sh, sw = self.scale
        D, H, W = x.shape[-3], x.shape[-2], x.shape[-1]
        up = F.interpolate(
            x,
            size=(D * sd, H * sh, W * sw),
            mode="trilinear",
            align_corners=False,
        )
        return self.tail(self.body(self.head(up)))
