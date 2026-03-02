"""Shared 3-D building blocks used across multiple model families."""
from __future__ import annotations

import math
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# VoxelShuffle — 3-D equivalent of nn.PixelShuffle
# ---------------------------------------------------------------------------

class VoxelShuffle(nn.Module):
    """3-D voxel shuffle (sub-pixel convolution upsampler).

    Rearranges ``(B, C*sd*sh*sw, D, H, W)`` → ``(B, C, D*sd, H*sh, W*sw)``.
    Supports both isotropic (single int) and anisotropic (3-tuple) scales.
    """

    def __init__(self, scale: Union[int, Tuple[int, int, int]]) -> None:
        super().__init__()
        if isinstance(scale, int):
            self.sd, self.sh, self.sw = scale, scale, scale
        else:
            self.sd, self.sh, self.sw = scale

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        factor = self.sd * self.sh * self.sw
        if C % factor != 0:
            raise ValueError(
                f"Channel dim {C} must be divisible by scale product "
                f"{self.sd}×{self.sh}×{self.sw}={factor}"
            )
        out_c = C // factor
        x = x.view(B, out_c, self.sd, self.sh, self.sw, D, H, W)
        x = x.permute(0, 1, 5, 2, 6, 3, 7, 4)
        x = x.contiguous().view(
            B, out_c, D * self.sd, H * self.sh, W * self.sw
        )
        return x

    def extra_repr(self) -> str:
        return f"scale=({self.sd}, {self.sh}, {self.sw})"


# ---------------------------------------------------------------------------
# ResBlock3D
# ---------------------------------------------------------------------------

class ResBlock3D(nn.Module):
    """3-D residual block (no BatchNorm — following EDSR convention).

    Parameters
    ----------
    channels:
        Number of feature channels.
    res_scale:
        Residual scaling factor (0.1 default, as in EDSR).
    kernel_size:
        Conv kernel size — 3 for isotropic features.
    dropout_p:
        Optional dropout probability (for MC-Dropout uncertainty).
    """

    def __init__(
        self,
        channels: int,
        res_scale: float = 0.1,
        kernel_size: int = 3,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        pad = kernel_size // 2
        self.body = nn.Sequential(
            nn.Conv3d(channels, channels, kernel_size, padding=pad),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, kernel_size, padding=pad),
        )
        self.res_scale = res_scale
        self.drop = nn.Dropout3d(p=dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.body(x)) * self.res_scale


# ---------------------------------------------------------------------------
# ChannelAttention3D — squeeze-excitation in 3-D
# ---------------------------------------------------------------------------

class ChannelAttention3D(nn.Module):
    """3-D channel attention (Squeeze-Excitation).

    Parameters
    ----------
    channels:
        Number of feature channels.
    reduction:
        Reduction ratio for the bottleneck.
    """

    def __init__(self, channels: int, reduction: int = 16) -> None:
        super().__init__()
        mid = max(channels // reduction, 4)
        self.avg_pool = nn.AdaptiveAvgPool3d(1)
        self.fc = nn.Sequential(
            nn.Flatten(),
            nn.Linear(channels, mid),
            nn.ReLU(inplace=True),
            nn.Linear(mid, channels),
            nn.Sigmoid(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C = x.shape[:2]
        w = self.fc(self.avg_pool(x)).view(B, C, 1, 1, 1)
        return x * w


# ---------------------------------------------------------------------------
# RCAB3D — Residual Channel Attention Block (3-D)
# ---------------------------------------------------------------------------

class RCAB3D(nn.Module):
    """3-D Residual Channel Attention Block (used in RCAN3D)."""

    def __init__(
        self,
        channels: int,
        reduction: int = 16,
        res_scale: float = 1.0,
        dropout_p: float = 0.0,
    ) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv3d(channels, channels, 3, padding=1),
            ChannelAttention3D(channels, reduction),
        )
        self.res_scale = res_scale
        self.drop = nn.Dropout3d(p=dropout_p) if dropout_p > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.drop(self.body(x)) * self.res_scale


# ---------------------------------------------------------------------------
# DenseLayer3D / DenseBlock3D — for RDN3D
# ---------------------------------------------------------------------------

class DenseLayer3D(nn.Module):
    def __init__(self, in_channels: int, growth_rate: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(in_channels, growth_rate, 3, padding=1),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.cat([x, self.conv(x)], dim=1)


class RDB3D(nn.Module):
    """Residual Dense Block for RDN3D."""

    def __init__(
        self,
        in_channels: int,
        growth_rate: int = 32,
        num_layers: int = 6,
    ) -> None:
        super().__init__()
        layers = []
        c = in_channels
        for _ in range(num_layers):
            layers.append(DenseLayer3D(c, growth_rate))
            c += growth_rate
        self.layers = nn.Sequential(*layers)
        self.lff = nn.Conv3d(c, in_channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.lff(self.layers(x))


# ---------------------------------------------------------------------------
# GDFN3D — Gated-Dconv Feed-Forward (Restormer-style) in 3-D
# ---------------------------------------------------------------------------

class GDFN3D(nn.Module):
    """3-D Gated Depth-wise conv Feed-Forward Network."""

    def __init__(self, channels: int, expansion: int = 4) -> None:
        super().__init__()
        hidden = channels * expansion
        self.norm = nn.LayerNorm(channels)
        self.proj_in = nn.Conv3d(channels, hidden * 2, 1)
        self.dw = nn.Conv3d(
            hidden * 2, hidden * 2, 3, padding=1, groups=hidden * 2
        )
        self.proj_out = nn.Conv3d(hidden, channels, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        # LayerNorm over channel dim
        x_n = self.norm(x.flatten(2).transpose(1, 2)).transpose(1, 2).view(B, C, D, H, W)
        x1, x2 = self.dw(self.proj_in(x_n)).chunk(2, dim=1)
        return x + self.proj_out(F.gelu(x1) * x2)


# ---------------------------------------------------------------------------
# UpsampleBlock3D — build upsampler from VoxelShuffle or trilinear
# ---------------------------------------------------------------------------

def make_upsampler_3d(
    channels: int,
    scale: Union[int, Tuple[int, int, int]],
    mode: str = "voxel_shuffle",
) -> nn.Sequential:
    """Build a 3-D upsampler block.

    Parameters
    ----------
    channels:
        Number of input/output feature channels.
    scale:
        Isotropic int or anisotropic (sd, sh, sw) tuple.
    mode:
        ``"voxel_shuffle"`` (sub-pixel conv) or ``"trilinear"``.
    """
    if isinstance(scale, int):
        sd, sh, sw = scale, scale, scale
    else:
        sd, sh, sw = scale

    if mode == "voxel_shuffle":
        factor = sd * sh * sw
        layers = [
            nn.Conv3d(channels, channels * factor, 3, padding=1),
            VoxelShuffle((sd, sh, sw)),
        ]
    elif mode == "trilinear":
        layers = [
            nn.Upsample(
                scale_factor=(sd, sh, sw), mode="trilinear", align_corners=False
            ),
            nn.Conv3d(channels, channels, 3, padding=1),
        ]
    else:
        raise ValueError(f"Unknown upsampler mode: {mode}")

    return nn.Sequential(*layers)
