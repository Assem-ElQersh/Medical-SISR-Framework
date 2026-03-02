"""kSpaceSR: k-space data-consistency SR for MRI."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import ResBlock3D, make_upsampler_3d
from ..registry import register_model


def kspace_consistency(
    x: torch.Tensor,
    y_ksp: torch.Tensor,
    mask: torch.Tensor,
    lam: float = 1.0,
) -> torch.Tensor:
    """Enforce k-space data consistency.

    Replaces measured k-space lines in the SR output's k-space with
    the observed values (data consistency projection).

    x_dc = IFFT[ mask·Y + (1−mask)·X_fft ]

    Parameters
    ----------
    x : ``(B, 1, D, H, W)`` — current SR estimate.
    y_ksp : ``(B, 1, D, H, W)`` complex — observed k-space.
    mask : ``(B, 1, 1, 1, W)`` bool or float.
    lam : DC strength (1 = full replacement, 0 = no correction).
    """
    X = torch.fft.fftshift(torch.fft.fftn(x, dim=(-3, -2, -1), norm="ortho"),
                           dim=(-3, -2, -1))
    X_dc = (1 - lam * mask) * X + lam * mask * y_ksp
    return torch.fft.ifftn(
        torch.fft.ifftshift(X_dc, dim=(-3, -2, -1)),
        dim=(-3, -2, -1), norm="ortho"
    ).real


@register_model("kspace_sr")
class KSpaceSR(Base3DSRModel):
    """k-Space Consistency SR for MRI.

    Iterates between a learned SR network and k-space data-consistency
    projections.  At each iteration:

    1. Apply learned SR network (EDSR-style).
    2. Project back to the measured k-space lines (data consistency).

    Parameters (from config)
    ------------------------
    features : int, default 64
    num_blocks : int, default 16
    num_iterations : int, default 3  (DC iterations at inference)
    dc_strength : float, default 1.0 (λ for DC projection)
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 64))
        nb = int(getattr(cfg, "num_blocks", 16))
        self.num_iter = int(getattr(cfg, "num_iterations", 3))
        self.dc_strength = float(getattr(cfg, "dc_strength", 1.0))
        up_mode = str(getattr(cfg, "upsampler", "voxel_shuffle"))

        self.head = nn.Conv3d(self.in_channels, f, 3, padding=1)
        self.body = nn.Sequential(
            *[ResBlock3D(f, res_scale=0.1, dropout_p=self.dropout_p)
              for _ in range(nb)],
            nn.Conv3d(f, f, 3, padding=1),
        )
        self.up = make_upsampler_3d(f, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(f, self.out_channels, 3, padding=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        feat = feat + self.body(feat)
        return self.tail(self.up(feat))

    def forward(
        self,
        x: torch.Tensor,
        y_ksp: Optional[torch.Tensor] = None,
        mask: Optional[torch.Tensor] = None,
        uncertainty: bool = False,
        n_samples: int = 8,
    ) -> torch.Tensor:
        """SR with optional k-space data consistency.

        Parameters
        ----------
        x : LR input ``(B, 1, D, H, W)``.
        y_ksp : Observed k-space ``(B, 1, D, H, W)`` complex.
        mask : Sampling mask.
        """
        if uncertainty and self.dropout_p > 0:
            return self._mc_forward(x, n_samples)

        sr = self.forward_features(x)

        if y_ksp is not None and mask is not None:
            for _ in range(self.num_iter):
                sr = kspace_consistency(sr, y_ksp, mask, self.dc_strength)
                sr = self.forward_features(
                    F.interpolate(sr, size=x.shape[-3:], mode="trilinear",
                                  align_corners=False)
                )

        return sr
