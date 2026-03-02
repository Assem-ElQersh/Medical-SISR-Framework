"""k-Space data consistency loss for MRI SR."""
from __future__ import annotations

import torch
import torch.nn as nn


class KSpaceLoss(nn.Module):
    """k-Space data consistency loss.

    Penalises deviation of the SR output's k-space from observed k-space
    measurements at sampled locations:

        L = ‖mask ⊙ (F(SR) − Y_ksp)‖²

    where F is the 3-D FFT, mask is the sampling mask, and Y_ksp is the
    observed (possibly zero-filled) k-space.

    Parameters
    ----------
    norm:
        FFT normalisation (``"ortho"`` recommended for stable gradients).
    reduction:
        ``"mean"`` | ``"sum"``.
    """

    def __init__(self, norm: str = "ortho", reduction: str = "mean") -> None:
        super().__init__()
        self.norm = norm
        self.reduction = reduction

    def forward(
        self,
        sr: torch.Tensor,
        y_ksp: torch.Tensor,
        mask: torch.Tensor,
    ) -> torch.Tensor:
        """
        Parameters
        ----------
        sr : ``(B, 1, D, H, W)`` — SR estimate.
        y_ksp : ``(B, 1, D, H, W)`` complex — observed k-space.
        mask : ``(B, 1, 1, 1, W)`` or broadcastable — sampling mask.
        """
        sr_ksp = torch.fft.fftshift(
            torch.fft.fftn(sr, dim=(-3, -2, -1), norm=self.norm),
            dim=(-3, -2, -1),
        )

        diff = mask * (sr_ksp - y_ksp)
        loss = diff.abs().pow(2)

        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()
