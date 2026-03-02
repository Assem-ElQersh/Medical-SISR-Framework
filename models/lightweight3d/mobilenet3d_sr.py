"""MobileNet3D-SR: depthwise separable 3-D convolutions for edge deployment."""
from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import make_upsampler_3d
from ..registry import register_model


class DepthwiseSep3D(nn.Module):
    """Depthwise separable 3-D convolution."""

    def __init__(self, in_ch: int, out_ch: int, stride: int = 1) -> None:
        super().__init__()
        self.dw = nn.Conv3d(in_ch, in_ch, 3, padding=1, stride=stride, groups=in_ch)
        self.pw = nn.Conv3d(in_ch, out_ch, 1)
        self.act = nn.ReLU6(inplace=True)
        self.bn1 = nn.BatchNorm3d(in_ch)
        self.bn2 = nn.BatchNorm3d(out_ch)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.act(self.bn1(self.dw(x)))
        return self.act(self.bn2(self.pw(x)))


class InvertedResidual3D(nn.Module):
    """MobileNetV2-style inverted residual block in 3-D."""

    def __init__(
        self, in_ch: int, out_ch: int, expand_ratio: int = 6
    ) -> None:
        super().__init__()
        hidden = in_ch * expand_ratio
        self.use_skip = in_ch == out_ch

        layers = []
        if expand_ratio != 1:
            layers += [nn.Conv3d(in_ch, hidden, 1), nn.BatchNorm3d(hidden), nn.ReLU6(inplace=True)]
        layers += [
            nn.Conv3d(hidden, hidden, 3, padding=1, groups=hidden),
            nn.BatchNorm3d(hidden),
            nn.ReLU6(inplace=True),
            nn.Conv3d(hidden, out_ch, 1),
            nn.BatchNorm3d(out_ch),
        ]
        self.conv = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.conv(x)
        if self.use_skip:
            return x + out
        return out


@register_model("mobilenet3d_sr")
class MobileNet3DSR(Base3DSRModel):
    """Lightweight 3-D SR for clinical edge deployment.

    Uses depthwise separable convolutions to minimise parameters and
    FLOPs while maintaining acceptable SR quality.

    Parameters (from config)
    ------------------------
    features : int, default 24
    num_blocks : int, default 8
    expand_ratio : int, default 6
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 24))
        nb = int(getattr(cfg, "num_blocks", 8))
        er = int(getattr(cfg, "expand_ratio", 6))
        up_mode = str(getattr(cfg, "upsampler", "trilinear"))

        self.head = DepthwiseSep3D(self.in_channels, f)
        self.body = nn.Sequential(
            *[InvertedResidual3D(f, f, er) for _ in range(nb)]
        )
        self.up = make_upsampler_3d(f, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(f, self.out_channels, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        feat = feat + self.body(feat)
        return self.tail(self.up(feat))
