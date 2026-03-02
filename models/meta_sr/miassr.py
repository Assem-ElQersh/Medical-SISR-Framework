"""MIASSR: Meta-learning Implicit Arbitrary-Scale SR for 3-D Medical Images.

Supports any continuous scale factor ``(sd, sh, sw)`` at inference time
without retraining.  A coordinate-conditioned MLP (meta-upscale module)
maps a target voxel coordinate + scale factor → upsampling weight offsets,
enabling implicit neural upsampling.

Inspired by:
- LIIF (Chen et al., CVPR 2021) — Local Implicit Image Function.
- MIASSR (He et al., 2023) — for medical images with GAN variant.

This implementation uses a pure fidelity (non-GAN) approach safe for
clinical use.
"""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import ResBlock3D, make_upsampler_3d
from ..registry import register_model


# ---------------------------------------------------------------------------
# Meta-Upscale MLP
# ---------------------------------------------------------------------------

class MetaUpscaleMLP(nn.Module):
    """Coordinate + scale conditioned MLP for implicit upsampling.

    Takes a feature vector at a low-resolution voxel plus the normalised
    target coordinate and scale, and predicts the value at that position.

    Input : ``feat_dim + 3 (coord) + 3 (scale)``
    Output: ``out_channels``

    Parameters
    ----------
    feat_dim : int
        Encoder feature dimension.
    hidden_dim : int
        MLP hidden dimension.
    out_channels : int
        Output channels (1 for single-channel SR).
    num_layers : int
        Number of MLP hidden layers.
    """

    def __init__(
        self,
        feat_dim: int,
        hidden_dim: int = 256,
        out_channels: int = 1,
        num_layers: int = 5,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = feat_dim + 3 + 3  # feat + coord + scale
        for i in range(num_layers):
            layers.append(nn.Linear(in_dim if i == 0 else hidden_dim, hidden_dim))
            layers.append(nn.ReLU(inplace=True))
        layers.append(nn.Linear(hidden_dim, out_channels))
        self.net = nn.Sequential(*layers)

    def forward(
        self,
        feat: torch.Tensor,
        coord: torch.Tensor,
        scale: torch.Tensor,
    ) -> torch.Tensor:
        """Predict HR voxel values from LR features + coordinates.

        Parameters
        ----------
        feat : ``(N, feat_dim)`` — flattened LR feature vectors.
        coord : ``(N, 3)`` — normalised target coordinates ∈ [-1, 1].
        scale : ``(N, 3)`` — scale factors (sd, sh, sw) per voxel.

        Returns
        -------
        ``(N, out_channels)``
        """
        inp = torch.cat([feat, coord, scale], dim=-1)
        return self.net(inp)


# ---------------------------------------------------------------------------
# LIIF-style feature querying
# ---------------------------------------------------------------------------

def query_features_3d(
    feat_map: torch.Tensor,
    query_coords: torch.Tensor,
) -> torch.Tensor:
    """Bilinearly sample LR feature map at continuous 3-D coordinates.

    Parameters
    ----------
    feat_map : ``(B, C, D, H, W)`` — LR feature map.
    query_coords : ``(B, N, 3)`` — normalised coordinates (z, y, x) ∈ [-1, 1].

    Returns
    -------
    ``(B, N, C)`` — sampled feature vectors.
    """
    # grid_sample expects (B, D, H, W, 3) → reshape coords
    B, N, _ = query_coords.shape
    grid = query_coords.unsqueeze(1).unsqueeze(1)  # (B, 1, 1, N, 3)
    sampled = F.grid_sample(
        feat_map, grid,
        mode="bilinear",
        padding_mode="border",
        align_corners=True,
    )  # (B, C, 1, 1, N)
    return sampled.squeeze(2).squeeze(2).permute(0, 2, 1)  # (B, N, C)


# ---------------------------------------------------------------------------
# MIASSR
# ---------------------------------------------------------------------------

@register_model("miassr")
class MIASSR(Base3DSRModel):
    """Meta-learning Implicit Arbitrary-Scale SR for 3-D Medical Images.

    Architecture
    ------------
    1. EDSR3D-style encoder (no upsampler) → LR feature map.
    2. At inference: generate a dense grid of HR target coordinates.
    3. Query LR feature map at each HR coordinate (bilinear sampling).
    4. Feed (feature, coord, scale) through MetaUpscaleMLP to predict value.
    5. Reshape predictions back to HR volume.

    The model supports **any** ``(sd, sh, sw)`` at inference — the scale
    only affects the coordinate grid, not the network weights.

    Parameters (from config)
    ------------------------
    features : int, default 64
    num_enc_blocks : int, default 16   (encoder residual blocks)
    mlp_hidden : int, default 256      (meta-MLP hidden dim)
    mlp_layers : int, default 5        (meta-MLP depth)
    inference_scale : list, default model.scale  (can be overridden at infer time)
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 64))
        n_enc = int(getattr(cfg, "num_enc_blocks", 16))
        mlp_h = int(getattr(cfg, "mlp_hidden", 256))
        mlp_l = int(getattr(cfg, "mlp_layers", 5))

        # Encoder (no upsampler — we upsample implicitly)
        self.head = nn.Conv3d(self.in_channels, f, 3, padding=1)
        self.body = nn.Sequential(
            *[ResBlock3D(f, res_scale=0.1, dropout_p=self.dropout_p)
              for _ in range(n_enc)],
            nn.Conv3d(f, f, 3, padding=1),
        )

        self.meta_mlp = MetaUpscaleMLP(
            feat_dim=f,
            hidden_dim=mlp_h,
            out_channels=self.out_channels,
            num_layers=mlp_l,
        )

    # ------------------------------------------------------------------
    # Coordinate grid generation
    # ------------------------------------------------------------------

    def _make_hr_coords(
        self,
        lr_shape: Tuple[int, int, int],
        hr_shape: Tuple[int, int, int],
        device: torch.device,
    ) -> torch.Tensor:
        """Generate normalised HR coordinates in [-1, 1].

        Returns
        -------
        ``(D_hr * H_hr * W_hr, 3)``
        """
        D, H, W = hr_shape
        zz = torch.linspace(-1, 1, D, device=device)
        yy = torch.linspace(-1, 1, H, device=device)
        xx = torch.linspace(-1, 1, W, device=device)
        grid_z, grid_y, grid_x = torch.meshgrid(zz, yy, xx, indexing="ij")
        coords = torch.stack([grid_x, grid_y, grid_z], dim=-1)  # (D,H,W,3)
        return coords.reshape(-1, 3)

    # ------------------------------------------------------------------
    # Forward
    # ------------------------------------------------------------------

    def forward_features(
        self,
        x: torch.Tensor,
        target_scale: Optional[Tuple[int, int, int]] = None,
    ) -> torch.Tensor:
        """Run arbitrary-scale SR.

        Parameters
        ----------
        x : ``(B, C, D, H, W)`` — LR input.
        target_scale : override scale at inference (e.g. ``(2, 3, 3)``).
            Defaults to ``self.scale`` from config.
        """
        B, C, D, H, W = x.shape
        sd, sh, sw = target_scale if target_scale is not None else self.scale
        D_hr, H_hr, W_hr = D * sd, H * sh, W * sw

        # Encode
        feat = self.head(x)
        feat = feat + self.body(feat)  # (B, f, D, H, W)

        # HR coordinate grid
        coords = self._make_hr_coords(
            (D, H, W), (D_hr, H_hr, W_hr), device=x.device
        )  # (N, 3)
        N = coords.shape[0]

        # Broadcast per-voxel scale vector
        scale_vec = torch.tensor(
            [sw, sh, sd], dtype=torch.float32, device=x.device
        ).unsqueeze(0).expand(N, -1)  # (N, 3) in (x,y,z) order

        # Query features for each batch item
        coords_b = coords.unsqueeze(0).expand(B, -1, -1)  # (B, N, 3)
        feat_q = query_features_3d(feat, coords_b)  # (B, N, f)

        # Flatten batch for MLP
        feat_flat = feat_q.reshape(B * N, -1)
        coord_flat = coords_b.reshape(B * N, 3)
        scale_flat = scale_vec.unsqueeze(0).expand(B, -1, -1).reshape(B * N, 3)

        out_flat = self.meta_mlp(feat_flat, coord_flat, scale_flat)  # (B*N, out_c)
        out = out_flat.reshape(B, D_hr, H_hr, W_hr, self.out_channels)
        out = out.permute(0, 4, 1, 2, 3)  # (B, out_c, D_hr, H_hr, W_hr)
        return out
