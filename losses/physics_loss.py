"""Physics-based consistency losses for medical SR."""
from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class PhysicsLoss(nn.Module):
    """Forward-model consistency loss: ‖A(SR) − LR‖².

    Constrains the SR output to be consistent with the observed LR
    measurement under the known degradation operator A.

    A(x) = blur(downsample(x))

    Parameters
    ----------
    scale:
        ``(sd, sh, sw)`` downsampling factors.
    reduction:
        ``"mean"`` | ``"sum"``.
    """

    def __init__(
        self,
        scale: Tuple[int, int, int] = (4, 1, 1),
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.scale = scale
        self.reduction = reduction

    def forward(
        self,
        sr: torch.Tensor,
        lr: torch.Tensor,
        psf: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """Compute ‖A(sr) - lr‖².

        Parameters
        ----------
        sr : ``(B, C, D*sd, H*sh, W*sw)``
        lr : ``(B, C, D, H, W)``
        psf : Optional 3-D PSF kernel to apply before downsampling.
        """
        sd, sh, sw = self.scale

        if psf is not None:
            B, C = sr.shape[:2]
            sr_blur = F.conv3d(sr, psf.expand(C, 1, -1, -1, -1),
                                padding=tuple(k // 2 for k in psf.shape[-3:]),
                                groups=C)
        else:
            sr_blur = sr

        sr_down = F.avg_pool3d(sr_blur, kernel_size=(sd, sh, sw),
                                stride=(sd, sh, sw))

        if sr_down.shape != lr.shape:
            sr_down = F.interpolate(sr_down, size=lr.shape[-3:],
                                    mode="trilinear", align_corners=False)

        return F.mse_loss(sr_down, lr, reduction=self.reduction)


class PSFConsistencyLoss(nn.Module):
    """PSF convolution consistency for microscopy SR.

    Loss = ‖PSF ⊛ SR − obs‖² where PSF is the known optical point-spread
    function and obs is the observed blurry image.
    """

    def __init__(
        self,
        psf: torch.Tensor,
        reduction: str = "mean",
    ) -> None:
        super().__init__()
        self.register_buffer("psf", psf)
        self.reduction = reduction

    def forward(self, sr: torch.Tensor, observed: torch.Tensor) -> torch.Tensor:
        B, C = sr.shape[:2]
        pad = tuple(k // 2 for k in self.psf.shape[-3:])
        psf_k = self.psf.expand(C, 1, *self.psf.shape[-3:])
        sr_conv = F.conv3d(sr, psf_k, padding=pad, groups=C)
        return F.mse_loss(sr_conv, observed, reduction=self.reduction)
