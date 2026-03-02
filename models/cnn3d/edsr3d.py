"""3-D EDSR: ResBlock3D (no BN) + VoxelShuffle upsampler."""
from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import ResBlock3D, make_upsampler_3d
from ..registry import register_model


@register_model("edsr3d")
class EDSR3D(Base3DSRModel):
    """3-D EDSR (Lim et al., 2017) adapted for volumetric medical SR.

    Key differences from 2-D EDSR:

    - All convolutions are ``Conv3d``.
    - Upsampler uses ``VoxelShuffle`` (3-D pixel shuffle) supporting
      anisotropic scales ``(sd, sh, sw)``.
    - No BatchNorm anywhere (training instability with small batches).
    - Residual scaling ``res_scale=0.1`` (default EDSR value).

    Parameters (from config)
    ------------------------
    features : int
        Number of feature channels (default 64).
    num_blocks : int
        Number of residual blocks (default 16).
    res_scale : float
        Residual scaling factor (default 0.1).
    upsampler : str
        ``"voxel_shuffle"`` | ``"trilinear"`` (default voxel_shuffle).
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 64))
        n = int(getattr(cfg, "num_blocks", 16))
        rs = float(getattr(cfg, "res_scale", 0.1))
        up_mode = str(getattr(cfg, "upsampler", "voxel_shuffle"))

        # Feature extraction head
        self.head = nn.Conv3d(self.in_channels, f, 3, padding=1)

        # Residual body
        self.body = nn.Sequential(
            *[ResBlock3D(f, res_scale=rs, dropout_p=self.dropout_p)
              for _ in range(n)],
            nn.Conv3d(f, f, 3, padding=1),
        )

        # Upsampler + reconstruction
        self.up = make_upsampler_3d(f, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(f, self.out_channels, 3, padding=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        feat = feat + self.body(feat)
        feat = self.up(feat)
        return self.tail(feat)
