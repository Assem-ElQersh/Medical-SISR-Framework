"""Volumetric GAN SR — 3-D Attention-ConvLSTM generator for global structure."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import ChannelAttention3D, make_upsampler_3d
from ..registry import register_model
from .discriminator3d import PatchDisc3D, FrequencyDisc3D


# ---------------------------------------------------------------------------
# ConvLSTM3D cell
# ---------------------------------------------------------------------------

class ConvLSTM3DCell(nn.Module):
    """Convolutional LSTM cell operating on 3-D feature volumes.

    Captures long-range volumetric dependencies across the depth axis.
    """

    def __init__(self, in_channels: int, hidden_channels: int) -> None:
        super().__init__()
        self.h = hidden_channels
        total = in_channels + hidden_channels
        self.gates = nn.Conv3d(total, hidden_channels * 4, 3, padding=1)

    def forward(
        self,
        x: torch.Tensor,
        state: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        B, _, D, H, W = x.shape
        device = x.device
        if state is None:
            h = torch.zeros(B, self.h, D, H, W, device=device)
            c = torch.zeros(B, self.h, D, H, W, device=device)
        else:
            h, c = state

        combined = torch.cat([x, h], dim=1)
        gates = self.gates(combined)
        i, f, g, o = gates.chunk(4, dim=1)
        i, f, o = torch.sigmoid(i), torch.sigmoid(f), torch.sigmoid(o)
        g = torch.tanh(g)
        c_next = f * c + i * g
        h_next = o * torch.tanh(c_next)
        return h_next, (h_next, c_next)


# ---------------------------------------------------------------------------
# Attention-enhanced encoder block
# ---------------------------------------------------------------------------

class AttentionEncoderBlock(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv3d(channels, channels, 3, padding=1),
            nn.LeakyReLU(0.2, inplace=True),
            nn.Conv3d(channels, channels, 3, padding=1),
        )
        self.ca = ChannelAttention3D(channels)
        self.act = nn.LeakyReLU(0.2, inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.act(x + self.ca(self.conv(x)))


# ---------------------------------------------------------------------------
# Generator
# ---------------------------------------------------------------------------

@register_model("volumetric_gan_sr")
class VolumetricGANSR(Base3DSRModel):
    """3-D Attention-ConvLSTM GAN generator for volumetric SR.

    Architecture
    ------------
    1. Shallow feature extraction (Conv3d).
    2. Stack of AttentionEncoderBlocks to capture local anatomy.
    3. ConvLSTM3D layer(s) to propagate context across slices.
    4. Upsampler (VoxelShuffle / trilinear).
    5. Reconstruction Conv3d.

    Discriminators (``patch_disc``, ``freq_disc``) are attached for
    use by :class:`GANTrainer`.

    Parameters (from config)
    ------------------------
    features : int, default 48
    num_enc_blocks : int, default 8
    lstm_hidden : int, default 48
    upsampler : str, default "voxel_shuffle"
    disc_features : int, default 32
    use_freq_disc : bool, default True
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 48))
        n_enc = int(getattr(cfg, "num_enc_blocks", 8))
        lh = int(getattr(cfg, "lstm_hidden", 48))
        up_mode = str(getattr(cfg, "upsampler", "voxel_shuffle"))
        df = int(getattr(cfg, "disc_features", 32))
        use_freq = bool(getattr(cfg, "use_freq_disc", True))

        self.head = nn.Conv3d(self.in_channels, f, 3, padding=1)
        self.enc_blocks = nn.Sequential(
            *[AttentionEncoderBlock(f) for _ in range(n_enc)]
        )
        self.lstm = ConvLSTM3DCell(f, lh)
        self.lstm_proj = nn.Conv3d(lh, f, 1)
        self.up = make_upsampler_3d(f, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(f, self.out_channels, 3, padding=1)

        # Discriminators
        self.patch_disc = PatchDisc3D(self.out_channels, df)
        self.freq_disc: nn.Module = (
            FrequencyDisc3D(self.out_channels, df) if use_freq
            else nn.Identity()
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        feat = self.enc_blocks(feat)
        h, _ = self.lstm(feat)
        feat = feat + self.lstm_proj(h)
        return self.tail(self.up(feat))

    def discriminate(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        p = self.patch_disc(x)
        f = self.freq_disc(x) if not isinstance(self.freq_disc, nn.Identity) else None
        return p, f
