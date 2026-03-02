"""DRFDCAN3D: Deep Residual Feature Distillation Channel Attention Network in 3-D.

Adapted from RFDN (Liu et al., 2020) for 3-D medical SR.  Each feature
distillation block splits channels into a "kept" path (passed to the next
block) and a "distilled" path (aggregated at the end), allowing efficient
multi-scale feature reuse without dense skip connections.
"""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import ChannelAttention3D, RCAB3D, make_upsampler_3d
from ..registry import register_model


# ---------------------------------------------------------------------------
# Feature Distillation Block
# ---------------------------------------------------------------------------

class FeatureDistillationBlock3D(nn.Module):
    """3-D Feature Distillation Block.

    Splits the input into two equal halves:
    - The first half is the "distilled" feature sent to the aggregation.
    - The second half passes through a conv branch (the "kept" feature)
      and is split again in the next step, recursively.

    After ``num_distill`` splits, all distilled features are concatenated
    and projected back to ``channels`` via a 1×1 conv.

    Parameters
    ----------
    channels : int
        Number of input/output feature channels (must be divisible by 2).
    num_distill : int
        Number of distillation steps (default 4).
    """

    def __init__(self, channels: int, num_distill: int = 4) -> None:
        super().__init__()
        assert channels % 2 == 0, "channels must be even for distillation split"
        self.num_distill = num_distill
        half = channels // 2

        # One conv per distillation step applied to the "kept" half
        self.dist_convs = nn.ModuleList([
            nn.Sequential(
                nn.Conv3d(half, half, 3, padding=1),
                nn.LeakyReLU(0.05, inplace=True),
            )
            for _ in range(num_distill)
        ])

        # Channel attention on the aggregated features
        total_distilled = half * num_distill + half  # last kept also collected
        self.agg = nn.Conv3d(total_distilled, channels, 1)
        self.ca = ChannelAttention3D(channels)
        self.act = nn.LeakyReLU(0.05, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        distilled: List[torch.Tensor] = []
        kept = x
        for conv in self.dist_convs:
            d, kept = kept.chunk(2, dim=1)
            distilled.append(d)
            kept = conv(kept)
        distilled.append(kept)  # final kept fragment

        agg = self.agg(torch.cat(distilled, dim=1))
        agg = self.ca(agg)
        return x + self.act(agg)


# ---------------------------------------------------------------------------
# DRFDCAN3D
# ---------------------------------------------------------------------------

@register_model("drfdcan3d")
class DRFDCAN3D(Base3DSRModel):
    """3-D Deep Residual Feature Distillation Channel Attention Network.

    Architecture
    ------------
    1. Shallow feature extraction (Conv3d).
    2. Stack of FeatureDistillationBlock3D for local feature distillation.
    3. RCAB3D blocks for global channel attention on medically relevant
       high-frequency features.
    4. Long skip + final conv body.
    5. VoxelShuffle upsampler + reconstruction.

    Parameters (from config)
    ------------------------
    features : int, default 52
    num_fdb_blocks : int, default 6   (FeatureDistillationBlock3D blocks)
    num_ca_blocks : int, default 4    (RCAB3D blocks after FDB)
    num_distill : int, default 4      (distillation steps inside each FDB)
    upsampler : str, default "voxel_shuffle"
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 52))
        n_fdb = int(getattr(cfg, "num_fdb_blocks", 6))
        n_ca = int(getattr(cfg, "num_ca_blocks", 4))
        nd = int(getattr(cfg, "num_distill", 4))
        up_mode = str(getattr(cfg, "upsampler", "voxel_shuffle"))

        # Ensure features is even for distillation
        if f % 2 != 0:
            f += 1

        self.head = nn.Conv3d(self.in_channels, f, 3, padding=1)

        self.fdb_blocks = nn.Sequential(
            *[FeatureDistillationBlock3D(f, nd) for _ in range(n_fdb)]
        )
        self.ca_blocks = nn.Sequential(
            *[RCAB3D(f, reduction=16, dropout_p=self.dropout_p)
              for _ in range(n_ca)]
        )
        self.body_tail = nn.Conv3d(f, f, 3, padding=1)

        self.up = make_upsampler_3d(f, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(f, self.out_channels, 3, padding=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        feat = feat + self.body_tail(self.ca_blocks(self.fdb_blocks(feat)))
        return self.tail(self.up(feat))
