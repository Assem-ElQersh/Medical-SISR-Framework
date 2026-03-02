"""Restormer3D: 3-D transposed channel attention + GDFN."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import GDFN3D, make_upsampler_3d
from ..registry import register_model


class TransposedAttention3D(nn.Module):
    """3-D Transposed Multi-head Attention (O(C²·DHW)).

    Computes attention across the channel dimension instead of spatial
    positions, making complexity linear in spatial resolution.
    """

    def __init__(self, dim: int, num_heads: int = 8, bias: bool = False) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.scale = (dim // num_heads) ** -0.5

        self.norm = nn.LayerNorm(dim)
        self.qkv = nn.Conv3d(dim, dim * 3, 1, bias=bias)
        self.qkv_dw = nn.Conv3d(dim * 3, dim * 3, 3, padding=1,
                                 groups=dim * 3, bias=bias)
        self.proj = nn.Conv3d(dim, dim, 1, bias=bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape

        # Norm in channel space
        xn = self.norm(x.flatten(2).transpose(1, 2)).transpose(1, 2).view(B, C, D, H, W)

        qkv = self.qkv_dw(self.qkv(xn))
        q, k, v = qkv.chunk(3, dim=1)  # each (B, C, D, H, W)

        H_n = self.num_heads
        head_dim = C // H_n

        q = q.view(B, H_n, head_dim, -1)   # (B, heads, head_dim, N)
        k = k.view(B, H_n, head_dim, -1)
        v = v.view(B, H_n, head_dim, -1)

        q = F.normalize(q, dim=-1)
        k = F.normalize(k, dim=-1)

        # Transposed attention: (B, heads, head_dim, head_dim)
        attn = (q @ k.transpose(-2, -1)) * self.scale
        attn = F.softmax(attn, dim=-1)

        out = (attn @ v).view(B, C, D, H, W)
        return x + self.proj(out)


class RestormerBlock3D(nn.Module):
    """One 3-D Restormer block: MDTA → GDFN."""

    def __init__(self, dim: int, num_heads: int = 8, expansion: int = 4) -> None:
        super().__init__()
        self.attn = TransposedAttention3D(dim, num_heads)
        self.ffn = GDFN3D(dim, expansion)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.ffn(self.attn(x))


@register_model("restormer3d")
class Restormer3D(Base3DSRModel):
    """3-D Restormer (Zamir et al., 2022) for medical SR.

    U-Net encoder-decoder where each level uses Restormer blocks.
    Complexity is O(C²·DHW) — viable for large volumes.

    Parameters (from config)
    ------------------------
    features : int, default 48
    num_blocks : list[int], default [4, 6, 6, 8]  (encoder depths)
    num_heads : list[int], default [1, 2, 4, 8]
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 48))
        nb = list(getattr(cfg, "num_blocks", [4, 6, 6, 8]))
        nh = list(getattr(cfg, "num_heads", [1, 2, 4, 8]))
        up_mode = str(getattr(cfg, "upsampler", "voxel_shuffle"))

        # Input projection
        self.inp_proj = nn.Conv3d(self.in_channels, f, 3, padding=1)

        # Encoder
        self.enc1 = nn.Sequential(*[RestormerBlock3D(f, nh[0]) for _ in range(nb[0])])
        self.down1 = nn.Conv3d(f, f * 2, 4, stride=2, padding=1)

        self.enc2 = nn.Sequential(*[RestormerBlock3D(f * 2, nh[1]) for _ in range(nb[1])])
        self.down2 = nn.Conv3d(f * 2, f * 4, 4, stride=2, padding=1)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            *[RestormerBlock3D(f * 4, nh[2]) for _ in range(nb[2])]
        )

        # Decoder
        self.up2 = nn.ConvTranspose3d(f * 4, f * 2, 2, stride=2)
        self.reduce2 = nn.Conv3d(f * 4, f * 2, 1)
        self.dec2 = nn.Sequential(*[RestormerBlock3D(f * 2, nh[1]) for _ in range(nb[1])])

        self.up1 = nn.ConvTranspose3d(f * 2, f, 2, stride=2)
        self.reduce1 = nn.Conv3d(f * 2, f, 1)
        self.dec1 = nn.Sequential(*[RestormerBlock3D(f, nh[0]) for _ in range(nb[0])])

        # Output
        self.out_proj = make_upsampler_3d(f, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(f, self.out_channels, 3, padding=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        inp = self.inp_proj(x)

        e1 = self.enc1(inp)
        e2 = self.enc2(self.down1(e1))
        b = self.bottleneck(self.down2(e2))

        d2 = self.dec2(self.reduce2(torch.cat([self.up2(b), e2], dim=1)))
        d1 = self.dec1(self.reduce1(torch.cat([self.up1(d2), e1], dim=1)))

        return self.tail(self.out_proj(d1))
