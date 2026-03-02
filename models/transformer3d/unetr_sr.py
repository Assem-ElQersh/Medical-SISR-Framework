"""UNETR-SR: ViT encoder (patch tokens) + CNN decoder for 3-D SR."""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import make_upsampler_3d
from ..registry import register_model


class PatchEmbed3D(nn.Module):
    """Embed 3-D patches as token sequences for ViT."""

    def __init__(
        self,
        in_channels: int,
        embed_dim: int,
        patch_size: int = 4,
    ) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.proj = nn.Conv3d(in_channels, embed_dim, patch_size, stride=patch_size)
        self.norm = nn.LayerNorm(embed_dim)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
        B, C, D, H, W = x.shape
        p = self.patch_size
        # Pad to multiple of patch size
        pd = (p - D % p) % p
        ph = (p - H % p) % p
        pw = (p - W % p) % p
        x = F.pad(x, (0, pw, 0, ph, 0, pd))
        x = self.proj(x)  # (B, embed, Dp/p, Hp/p, Wp/p)
        B, E, Dp, Hp, Wp = x.shape
        tokens = x.flatten(2).transpose(1, 2)  # (B, N, E)
        tokens = self.norm(tokens)
        return tokens, (Dp, Hp, Wp)


class TransformerEncoder(nn.Module):
    """Stack of standard ViT transformer encoder layers."""

    def __init__(
        self,
        embed_dim: int,
        num_layers: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        layer = nn.TransformerEncoderLayer(
            d_model=embed_dim,
            nhead=num_heads,
            dim_feedforward=int(embed_dim * mlp_ratio),
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.layers = nn.TransformerEncoder(layer, num_layers=num_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)


class DecoderBlock3D(nn.Module):
    """One decoder stage: upsample 2× + skip connection + conv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int) -> None:
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
        self.conv = nn.Sequential(
            nn.Conv3d(in_ch + skip_ch, out_ch, 3, padding=1),
            nn.GroupNorm(max(1, out_ch // 8), out_ch),
            nn.GELU(),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.GroupNorm(max(1, out_ch // 8), out_ch),
            nn.GELU(),
        )

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        if x.shape != skip.shape:
            x = F.interpolate(x, size=skip.shape[2:], mode="trilinear",
                              align_corners=False)
        return self.conv(torch.cat([x, skip], dim=1))


@register_model("unetr_sr")
class UNETRSR(Base3DSRModel):
    """UNETR-style model for 3-D SR.

    ViT encodes patch tokens at multiple depths.  A CNN decoder with
    skip connections progressively upsamples to the SR output resolution.

    Parameters (from config)
    ------------------------
    features : int, default 64
    embed_dim : int, default 768
    num_layers : int, default 12
    num_heads : int, default 12
    patch_size : int, default 4
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 64))
        e = int(getattr(cfg, "embed_dim", 384))
        n_lay = int(getattr(cfg, "num_layers", 6))
        n_hd = int(getattr(cfg, "num_heads", 6))
        ps = int(getattr(cfg, "patch_size", 4))
        up_mode = str(getattr(cfg, "upsampler", "voxel_shuffle"))

        self.patch_embed = PatchEmbed3D(self.in_channels, e, patch_size=ps)
        self.encoder = TransformerEncoder(e, n_lay, n_hd)

        # CNN skip encoder (mirror of decoder depth)
        self.enc1 = nn.Sequential(
            nn.Conv3d(self.in_channels, f, 3, padding=1), nn.GELU(),
            nn.Conv3d(f, f, 3, padding=1), nn.GELU(),
        )
        self.enc2 = nn.Sequential(
            nn.Conv3d(f, f * 2, 3, stride=2, padding=1), nn.GELU(),
            nn.Conv3d(f * 2, f * 2, 3, padding=1), nn.GELU(),
        )

        # Bottleneck projection
        self.bottleneck = nn.Conv3d(e, f * 4, 1)

        # Decoder
        self.dec2 = DecoderBlock3D(f * 4, f * 2, f * 2)
        self.dec1 = DecoderBlock3D(f * 2, f, f)

        self.up = make_upsampler_3d(f, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(f, self.out_channels, 3, padding=1)

        self.patch_size = ps
        self.embed_dim = e

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape

        # CNN encoder skips
        s1 = self.enc1(x)                # (B, f, D, H, W)
        s2 = self.enc2(s1)               # (B, 2f, D/2, H/2, W/2)

        # ViT encoder
        tokens, (Dp, Hp, Wp) = self.patch_embed(x)
        tokens = self.encoder(tokens)

        # Reshape tokens → spatial feature map
        vit_feat = tokens.transpose(1, 2).view(B, self.embed_dim, Dp, Hp, Wp)
        vit_feat = self.bottleneck(vit_feat)  # (B, 4f, Dp, Hp, Wp)

        # Decoder
        d2 = self.dec2(vit_feat, s2)
        d1 = self.dec1(d2, s1)

        return self.tail(self.up(d1))
