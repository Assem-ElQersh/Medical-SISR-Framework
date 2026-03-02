"""SwinIR3D: 3-D SwinIR with W-MSA3D and SW-MSA3D window attention."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import make_upsampler_3d, GDFN3D
from ..registry import register_model


def window_partition_3d(
    x: torch.Tensor, window_size: int
) -> torch.Tensor:
    """Partition a volume into non-overlapping 3-D windows.

    Parameters
    ----------
    x : ``(B, D, H, W, C)``
    window_size : window edge length (cubic)

    Returns
    -------
    windows : ``(num_windows*B, ws, ws, ws, C)``
    """
    B, D, H, W, C = x.shape
    ws = window_size
    x = x.view(B, D // ws, ws, H // ws, ws, W // ws, ws, C)
    windows = x.permute(0, 1, 3, 5, 2, 4, 6, 7).contiguous()
    windows = windows.view(-1, ws, ws, ws, C)
    return windows


def window_reverse_3d(
    windows: torch.Tensor, window_size: int, D: int, H: int, W: int
) -> torch.Tensor:
    """Reverse 3-D window partition."""
    ws = window_size
    B = int(windows.shape[0] / (D * H * W // ws ** 3))
    x = windows.view(B, D // ws, H // ws, W // ws, ws, ws, ws, -1)
    x = x.permute(0, 1, 4, 2, 5, 3, 6, 7).contiguous()
    x = x.view(B, D, H, W, -1)
    return x


class WindowAttention3D(nn.Module):
    """3-D shifted window multi-head self-attention (W-MSA3D / SW-MSA3D)."""

    def __init__(
        self,
        dim: int,
        window_size: int,
        num_heads: int,
        shift: bool = False,
        qkv_bias: bool = True,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.dim = dim
        self.ws = window_size
        self.num_heads = num_heads
        self.shift = shift
        self.scale = (dim // num_heads) ** -0.5

        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)
        self.attn_drop = nn.Dropout(dropout)
        self.proj_drop = nn.Dropout(dropout)

        # 3-D relative position bias
        ws = window_size
        self.rel_pos_bias = nn.Parameter(
            torch.zeros((2 * ws - 1) ** 3, num_heads)
        )
        nn.init.trunc_normal_(self.rel_pos_bias, std=0.02)
        self._build_rel_pos_index(ws)

    def _build_rel_pos_index(self, ws: int) -> None:
        coords = torch.stack(torch.meshgrid(
            *[torch.arange(ws)] * 3, indexing="ij"
        ))  # (3, ws, ws, ws)
        coords_flat = coords.flatten(1)  # (3, ws³)
        rel = coords_flat[:, :, None] - coords_flat[:, None, :]  # (3, ws³, ws³)
        rel = rel.permute(1, 2, 0).contiguous()  # (ws³, ws³, 3)
        rel += ws - 1  # shift to positive
        rel[:, :, 0] *= (2 * ws - 1) ** 2
        rel[:, :, 1] *= (2 * ws - 1)
        self.register_buffer("rel_idx", rel.sum(-1))  # (ws³, ws³)

    def forward(
        self, x: torch.Tensor, attn_mask: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        B_, N, C = x.shape
        H = self.num_heads
        head_dim = C // H

        qkv = self.qkv(x).reshape(B_, N, 3, H, head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv.unbind(0)

        q = q * self.scale
        attn = q @ k.transpose(-2, -1)

        # Relative position bias
        rel_bias = self.rel_pos_bias[self.rel_idx.view(-1)].view(N, N, H)
        attn = attn + rel_bias.permute(2, 0, 1).unsqueeze(0)

        if attn_mask is not None:
            nW = attn_mask.shape[0]
            attn = attn.view(B_ // nW, nW, H, N, N)
            attn = attn + attn_mask.unsqueeze(1).unsqueeze(0)
            attn = attn.view(-1, H, N, N)

        attn = self.attn_drop(F.softmax(attn, dim=-1))
        x = (attn @ v).transpose(1, 2).reshape(B_, N, C)
        return self.proj_drop(self.proj(x))


class SwinTransformerBlock3D(nn.Module):
    """3-D Swin Transformer Block with W-MSA or SW-MSA."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        window_size: int = 4,
        shift: bool = False,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.ws = window_size
        self.shift = shift

        self.norm1 = nn.LayerNorm(dim)
        self.attn = WindowAttention3D(dim, window_size, num_heads,
                                      shift=shift, dropout=dropout)
        self.norm2 = nn.LayerNorm(dim)
        hidden = int(dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(dim, hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, dim),
            nn.Dropout(dropout),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, D, H, W, C = x.shape
        ws = self.ws

        # Pad to multiple of window size
        pad_d = (ws - D % ws) % ws
        pad_h = (ws - H % ws) % ws
        pad_w = (ws - W % ws) % ws
        if pad_d + pad_h + pad_w:
            x = F.pad(x, (0, 0, 0, pad_w, 0, pad_h, 0, pad_d))
        _, Dp, Hp, Wp, _ = x.shape

        # Cyclic shift
        if self.shift:
            shift = ws // 2
            x = torch.roll(x, shifts=(-shift, -shift, -shift), dims=(1, 2, 3))
            attn_mask = self._compute_mask(Dp, Hp, Wp, shift, x.device)
        else:
            attn_mask = None

        # Partition → attention → reverse
        windows = window_partition_3d(x, ws).view(-1, ws ** 3, C)
        attn_out = self.attn(self.norm1(windows), attn_mask)
        attn_out = windows + attn_out
        attn_out = attn_out + self.mlp(self.norm2(attn_out))
        x = window_reverse_3d(attn_out.view(-1, ws, ws, ws, C), ws, Dp, Hp, Wp)

        # Undo cyclic shift
        if self.shift:
            x = torch.roll(x, shifts=(shift, shift, shift), dims=(1, 2, 3))

        # Remove padding
        if pad_d + pad_h + pad_w:
            x = x[:, :D, :H, :W, :].contiguous()

        return x

    def _compute_mask(
        self, D: int, H: int, W: int, shift: int, device: torch.device
    ) -> torch.Tensor:
        img_mask = torch.zeros(1, D, H, W, 1, device=device)
        slices = [
            (slice(0, -self.ws), slice(0, -self.ws), slice(0, -self.ws)),
            (slice(0, -self.ws), slice(0, -self.ws), slice(-self.ws, -shift)),
            (slice(0, -self.ws), slice(0, -self.ws), slice(-shift, None)),
            (slice(0, -self.ws), slice(-self.ws, -shift), slice(0, -self.ws)),
            (slice(0, -self.ws), slice(-self.ws, -shift), slice(-self.ws, -shift)),
            (slice(0, -self.ws), slice(-self.ws, -shift), slice(-shift, None)),
            (slice(0, -self.ws), slice(-shift, None), slice(0, -self.ws)),
            (slice(0, -self.ws), slice(-shift, None), slice(-self.ws, -shift)),
            (slice(0, -self.ws), slice(-shift, None), slice(-shift, None)),
        ]
        cnt = 0
        for d_s, h_s, w_s in slices:
            img_mask[:, d_s, h_s, w_s, :] = cnt
            cnt += 1

        mask_windows = window_partition_3d(img_mask, self.ws).view(-1, self.ws ** 3)
        attn_mask = mask_windows.unsqueeze(1) - mask_windows.unsqueeze(2)
        return attn_mask.masked_fill(attn_mask != 0, -100.0).masked_fill(attn_mask == 0, 0.0)


class RSTB3D(nn.Module):
    """Residual Swin Transformer Block (3-D) — stack of STB3D + skip conv."""

    def __init__(
        self,
        dim: int,
        num_blocks: int = 6,
        num_heads: int = 6,
        window_size: int = 4,
        mlp_ratio: float = 4.0,
    ) -> None:
        super().__init__()
        self.blocks = nn.ModuleList([
            SwinTransformerBlock3D(
                dim, num_heads, window_size,
                shift=(i % 2 == 1),
                mlp_ratio=mlp_ratio,
            )
            for i in range(num_blocks)
        ])
        self.conv = nn.Conv3d(dim, dim, 3, padding=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, D, H, W) → rearrange for transformer → rearrange back
        B, C, D, H, W = x.shape
        feat = x.permute(0, 2, 3, 4, 1)  # (B, D, H, W, C)
        for blk in self.blocks:
            feat = blk(feat)
        feat = feat.permute(0, 4, 1, 2, 3)  # (B, C, D, H, W)
        return x + self.conv(feat)


@register_model("swinir3d")
class SwinIR3D(Base3DSRModel):
    """3-D SwinIR (Liang et al., 2021) for volumetric medical SR.

    Parameters (from config)
    ------------------------
    features : int, default 60
    num_rstb : int, default 6  (number of RSTB blocks)
    num_blocks : int, default 6 (Swin blocks per RSTB)
    num_heads : int, default 6
    window_size : int, default 4
    mlp_ratio : float, default 4.0
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 60))
        n_rstb = int(getattr(cfg, "num_rstb", 6))
        n_blk = int(getattr(cfg, "num_blocks", 6))
        n_hd = int(getattr(cfg, "num_heads", 6))
        ws = int(getattr(cfg, "window_size", 4))
        mlp = float(getattr(cfg, "mlp_ratio", 4.0))
        up_mode = str(getattr(cfg, "upsampler", "voxel_shuffle"))

        self.head = nn.Conv3d(self.in_channels, f, 3, padding=1)
        self.body = nn.Sequential(
            *[RSTB3D(f, n_blk, n_hd, ws, mlp) for _ in range(n_rstb)],
            nn.Conv3d(f, f, 3, padding=1),
        )
        self.up = make_upsampler_3d(f, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(f, self.out_channels, 3, padding=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        feat = feat + self.body(feat)
        return self.tail(self.up(feat))
