"""RDVT3D: Residual Dense Vision Transformer for 3-D Medical SR.

Combines dense feature connections between transformer blocks (like RDN)
with 3-D window attention (like SwinIR3D).  Dense connections allow
each block to access features from all preceding blocks, which helps
preserve fine anatomical structures across depth.

Reference concept: Liu et al. (RDN, CVPR 2018) + Liang et al. (SwinIR, ICCV 2021).
"""
from __future__ import annotations

from typing import List, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import make_upsampler_3d, GDFN3D
from ..registry import register_model
from .swinir3d import (
    window_partition_3d,
    window_reverse_3d,
    WindowAttention3D,
)


# ---------------------------------------------------------------------------
# Dense Transformer Block (DTB)
# ---------------------------------------------------------------------------

class TransformerLayer3D(nn.Module):
    """One transformer layer: LN → W-MSA3D + residual → LN → FFN + residual."""

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        shift: bool = False,
        ffn_expansion: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention3D(dim, window_size, num_heads, shift, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        self.ffn = GDFN3D(dim, ffn_expansion)
        self.ws = window_size

    def _pad_to_window(self, x: torch.Tensor) -> Tuple[torch.Tensor, Tuple[int, int, int]]:
        """Pad spatial dims to multiples of window_size."""
        B, C, D, H, W = x.shape
        ws = self.ws
        pd = (ws - D % ws) % ws
        ph = (ws - H % ws) % ws
        pw = (ws - W % ws) % ws
        if pd > 0 or ph > 0 or pw > 0:
            x = F.pad(x, (0, pw, 0, ph, 0, pd))
        return x, (pd, ph, pw)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, D, H, W = x.shape
        x_pad, (pd, ph, pw) = self._pad_to_window(x)
        _, _, Dp, Hp, Wp = x_pad.shape

        # (B, C, D, H, W) → (B, D, H, W, C) for attention
        xp = x_pad.permute(0, 2, 3, 4, 1)
        xp_norm = self.norm1(xp)

        windows = window_partition_3d(xp_norm, self.ws)  # (nW*B, ws, ws, ws, C)
        nW = windows.shape[0] // B
        windows_flat = windows.view(-1, self.ws ** 3, C)

        attn_out = self.attn(windows_flat)
        attn_out = attn_out.view(-1, self.ws, self.ws, self.ws, C)
        xp_attn = window_reverse_3d(attn_out, self.ws, Dp, Hp, Wp)

        xp = xp + xp_attn
        xp = xp + self.norm2(xp)

        # Back to (B, C, D, H, W)
        out = xp.permute(0, 4, 1, 2, 3)
        out = self.ffn(out)

        # Unpad
        out = out[:, :, :D, :H, :W]
        return out


class DenseTransformerBlock3D(nn.Module):
    """Dense Transformer Block (DTB).

    Contains ``num_layers`` TransformerLayer3D.  Each layer receives as
    input the concatenation of all preceding feature maps (dense connection),
    projected back to ``dim`` via a 1×1 conv bottleneck (local feature fusion).

    Parameters
    ----------
    dim : int
        Feature channels throughout the block.
    num_layers : int
        Number of transformer layers in this block.
    window_size : int
    num_heads : int
    ffn_expansion : int
    dropout : float
    """

    def __init__(
        self,
        dim: int,
        num_layers: int = 4,
        window_size: int = 4,
        num_heads: int = 4,
        ffn_expansion: int = 4,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.layers = nn.ModuleList([
            TransformerLayer3D(dim, window_size, num_heads,
                               shift=(i % 2 == 1),
                               ffn_expansion=ffn_expansion,
                               dropout=dropout)
            for i in range(num_layers)
        ])
        # LFF: compress concatenated dense features back to dim
        self.lff = nn.Conv3d(dim * (num_layers + 1), dim, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats: List[torch.Tensor] = [x]
        cur = x
        for layer in self.layers:
            cur = layer(cur)
            feats.append(cur)
        agg = torch.cat(feats, dim=1)  # (B, dim*(num_layers+1), D, H, W)
        return x + self.lff(agg)


# ---------------------------------------------------------------------------
# RDVT3D
# ---------------------------------------------------------------------------

@register_model("rdvt3d")
class RDVT3D(Base3DSRModel):
    """Residual Dense Vision Transformer for 3-D Medical SR.

    Architecture
    ------------
    1. Shallow feature extraction (Conv3d).
    2. Stack of DenseTransformerBlock3D with dense inter-block connections.
    3. Global feature fusion (1×1 conv over all block outputs).
    4. VoxelShuffle upsampler + reconstruction conv.

    Parameters (from config)
    ------------------------
    dim : int, default 60            — feature dimension
    num_blocks : int, default 6      — number of DTBs
    num_layers : int, default 4      — transformer layers per DTB
    window_size : int, default 4     — attention window size (cubic)
    num_heads : int, default 4       — attention heads
    ffn_expansion : int, default 4   — FFN expansion ratio
    dropout : float, default 0.0
    upsampler : str, default "voxel_shuffle"
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        dim = int(getattr(cfg, "dim", 60))
        n_blocks = int(getattr(cfg, "num_blocks", 6))
        n_layers = int(getattr(cfg, "num_layers", 4))
        ws = int(getattr(cfg, "window_size", 4))
        nh = int(getattr(cfg, "num_heads", 4))
        ffn_exp = int(getattr(cfg, "ffn_expansion", 4))
        drop = float(getattr(cfg, "dropout", 0.0))
        up_mode = str(getattr(cfg, "upsampler", "voxel_shuffle"))

        self.head = nn.Conv3d(self.in_channels, dim, 3, padding=1)

        self.dtbs = nn.ModuleList([
            DenseTransformerBlock3D(dim, n_layers, ws, nh, ffn_exp, drop)
            for _ in range(n_blocks)
        ])

        # Global feature fusion across all DTB outputs
        self.gff = nn.Sequential(
            nn.Conv3d(dim * n_blocks, dim, 1),
            nn.Conv3d(dim, dim, 3, padding=1),
        )

        self.up = make_upsampler_3d(dim, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(dim, self.out_channels, 3, padding=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        block_outs: List[torch.Tensor] = []
        cur = feat
        for dtb in self.dtbs:
            cur = dtb(cur)
            block_outs.append(cur)

        fused = self.gff(torch.cat(block_outs, dim=1))
        feat = feat + fused
        return self.tail(self.up(feat))
