"""CARE: Content-Aware Image Restoration (Weigert et al., 2018)."""
from __future__ import annotations

from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import make_upsampler_3d
from ..registry import register_model


class ConvBlock3D(nn.Module):
    def __init__(
        self, in_ch: int, out_ch: int, dropout_p: float = 0.0
    ) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv3d(in_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
            nn.Dropout3d(p=dropout_p),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
            nn.BatchNorm3d(out_ch),
            nn.ReLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


@register_model("care")
class CARE(Base3DSRModel):
    """CARE (Weigert et al., 2018) for 3-D microscopy restoration and SR.

    U-Net architecture trained on paired noisy/clean data with an explicit
    noise model (Poisson/Gaussian) built into the loss.  When called with
    ``uncertainty=True``, the test-time MC-Dropout path estimates aleatoric
    uncertainty.

    Parameters (from config)
    ------------------------
    features : int, default 32
    depth : int, default 4 (U-Net encoder depth)
    dropout_p : float, default 0.1 (enabled for MC-Dropout)
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 32))
        depth = int(getattr(cfg, "depth", 4))
        up_mode = str(getattr(cfg, "upsampler", "trilinear"))

        # Encoder
        self.encoders = nn.ModuleList()
        self.pools = nn.ModuleList()
        ch = f
        prev = self.in_channels
        for _ in range(depth):
            self.encoders.append(ConvBlock3D(prev, ch, self.dropout_p))
            self.pools.append(nn.MaxPool3d(2))
            prev = ch
            ch = min(ch * 2, 512)

        # Bottleneck
        self.bottleneck = ConvBlock3D(prev, ch, self.dropout_p)

        # Decoder
        self.upsamples = nn.ModuleList()
        self.decoders = nn.ModuleList()
        dec_ch = ch
        enc_channels = [min(f * (2 ** i), 512) for i in range(depth)]
        for skip_ch in reversed(enc_channels):
            self.upsamples.append(
                nn.Upsample(scale_factor=2, mode="trilinear", align_corners=False)
            )
            self.decoders.append(
                ConvBlock3D(dec_ch + skip_ch, skip_ch, self.dropout_p)
            )
            dec_ch = skip_ch

        self.up = make_upsampler_3d(f, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(f, self.out_channels, 1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        skips = []
        h = x
        for enc, pool in zip(self.encoders, self.pools):
            h = enc(h)
            skips.append(h)
            h = pool(h)

        h = self.bottleneck(h)

        for up, dec, skip in zip(self.upsamples, self.decoders, reversed(skips)):
            h = up(h)
            if h.shape != skip.shape:
                h = F.interpolate(h, size=skip.shape[2:], mode="trilinear",
                                  align_corners=False)
            h = dec(torch.cat([h, skip], dim=1))

        return self.tail(self.up(h))
