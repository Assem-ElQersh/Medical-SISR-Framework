"""3-D RDN: Residual Dense Network in 3-D."""
from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import RDB3D, make_upsampler_3d
from ..registry import register_model


@register_model("rdn3d")
class RDN3D(Base3DSRModel):
    """3-D Residual Dense Network (Zhang et al., 2018).

    Architecture: Shallow feature extraction → N×RDB3D → Global feature
    fusion (GFF) → Dense feature fusion (DFF) → Upsampler.

    Parameters (from config)
    ------------------------
    features : int, default 64
    growth_rate : int, default 32
    num_blocks : int, default 16 (number of RDB blocks)
    num_layers : int, default 8  (dense layers per block)
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 64))
        g = int(getattr(cfg, "growth_rate", 32))
        n = int(getattr(cfg, "num_blocks", 16))
        d = int(getattr(cfg, "num_layers", 8))
        up_mode = str(getattr(cfg, "upsampler", "voxel_shuffle"))

        # Shallow feature extraction (two conv layers)
        self.sfe1 = nn.Conv3d(self.in_channels, f, 3, padding=1)
        self.sfe2 = nn.Conv3d(f, f, 3, padding=1)

        # Residual dense blocks
        self.rdbs = nn.ModuleList([
            RDB3D(f, growth_rate=g, num_layers=d) for _ in range(n)
        ])

        # Global feature fusion
        self.gff = nn.Sequential(
            nn.Conv3d(f * n, f, 1),
            nn.Conv3d(f, f, 3, padding=1),
        )

        # Upsampler
        self.up = make_upsampler_3d(f, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(f, self.out_channels, 3, padding=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        sfe1 = self.sfe1(x)
        sfe2 = self.sfe2(sfe1)

        rdb_outs = []
        h = sfe2
        for rdb in self.rdbs:
            h = rdb(h)
            rdb_outs.append(h)

        # Global feature fusion: cat all RDB outputs + long skip
        gff = self.gff(torch.cat(rdb_outs, dim=1))
        feat = gff + sfe1  # global residual from SFE1

        return self.tail(self.up(feat))
