"""3-D RCAN: Residual Channel Attention Network in 3-D."""
from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import RCAB3D, make_upsampler_3d
from ..registry import register_model


class ResidualGroup3D(nn.Module):
    """One residual group = num_rcab RCAB blocks + one long skip conv."""

    def __init__(
        self,
        channels: int,
        num_rcab: int = 20,
        reduction: int = 16,
        res_scale: float = 1.0,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.body = nn.Sequential(
            *[RCAB3D(channels, reduction, res_scale, dropout_p)
              for _ in range(num_rcab)],
            nn.Conv3d(channels, channels, 3, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.body(x)


@register_model("rcan3d")
class RCAN3D(Base3DSRModel):
    """3-D RCAN (Zhang et al., 2018).

    Hierarchy: ResidualGroups → RCAB blocks → 3-D channel attention.

    Parameters (from config)
    ------------------------
    features : int, default 64
    num_groups : int, default 10
    num_rcab : int, default 20  (per group)
    reduction : int, default 16 (CA reduction ratio)
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 64))
        ng = int(getattr(cfg, "num_groups", 10))
        nr = int(getattr(cfg, "num_rcab", 20))
        red = int(getattr(cfg, "reduction", 16))
        up_mode = str(getattr(cfg, "upsampler", "voxel_shuffle"))

        self.head = nn.Conv3d(self.in_channels, f, 3, padding=1)
        self.body = nn.Sequential(
            *[ResidualGroup3D(f, nr, red, dropout_p=self.dropout_p)
              for _ in range(ng)],
            nn.Conv3d(f, f, 3, padding=1),
        )
        self.up = make_upsampler_3d(f, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(f, self.out_channels, 3, padding=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        feat = feat + self.body(feat)
        return self.tail(self.up(feat))
