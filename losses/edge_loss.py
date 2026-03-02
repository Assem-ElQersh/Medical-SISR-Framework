"""Edge-aware and Total Variation losses for 3-D medical SR."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sobel_kernels_3d(device: torch.device) -> torch.Tensor:
    """Return 3-D Sobel kernels as ``(3, 1, 3, 3, 3)`` tensor.

    The three kernels compute finite-difference gradients along D, H, W.
    """
    # Sobel in z (depth)
    kz = torch.tensor([
        [[-1, -2, -1], [-2, -4, -2], [-1, -2, -1]],
        [[ 0,  0,  0], [ 0,  0,  0], [ 0,  0,  0]],
        [[ 1,  2,  1], [ 2,  4,  2], [ 1,  2,  1]],
    ], dtype=torch.float32)

    # Sobel in y (height)
    ky = torch.tensor([
        [[-1, -2, -1], [ 0,  0,  0], [ 1,  2,  1]],
        [[-2, -4, -2], [ 0,  0,  0], [ 2,  4,  2]],
        [[-1, -2, -1], [ 0,  0,  0], [ 1,  2,  1]],
    ], dtype=torch.float32)

    # Sobel in x (width)
    kx = torch.tensor([
        [[-1,  0,  1], [-2,  0,  2], [-1,  0,  1]],
        [[-2,  0,  2], [-4,  0,  4], [-2,  0,  2]],
        [[-1,  0,  1], [-2,  0,  2], [-1,  0,  1]],
    ], dtype=torch.float32)

    kernels = torch.stack([kz, ky, kx], dim=0).unsqueeze(1)  # (3, 1, 3, 3, 3)
    return kernels.to(device)


class EdgeAwareLoss(nn.Module):
    """3-D Sobel gradient magnitude loss.

    Penalises the difference in edge structure between SR and HR:

        L_edge = ‖|∇SR| − |∇HR|‖₁

    where ∇ is the 3-D Sobel gradient magnitude.  This encourages the
    model to recover sharp boundaries (vessel walls, tissue interfaces)
    without penalising sub-voxel phase shifts that L1 on raw intensities
    would punish.

    Parameters
    ----------
    reduction : ``"mean"`` | ``"sum"``
    """

    def __init__(self, reduction: str = "mean") -> None:
        super().__init__()
        self.reduction = reduction
        self._kernels: torch.Tensor | None = None

    def _grad_mag(self, x: torch.Tensor) -> torch.Tensor:
        if self._kernels is None or self._kernels.device != x.device:
            self._kernels = _sobel_kernels_3d(x.device)

        B, C = x.shape[:2]
        k = self._kernels.expand(3 * C, 1, 3, 3, 3)
        x_rep = x.repeat_interleave(3, dim=1)  # (B, 3C, D, H, W)
        grads = F.conv3d(x_rep, k, padding=1, groups=3 * C)
        # grads: (B, 3C, D, H, W) → split into 3 directions
        gz, gy, gx = grads[:, 0::3], grads[:, 1::3], grads[:, 2::3]
        return (gz ** 2 + gy ** 2 + gx ** 2).sqrt()

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        grad_pred = self._grad_mag(pred)
        grad_target = self._grad_mag(target)
        loss = (grad_pred - grad_target).abs()
        if self.reduction == "mean":
            return loss.mean()
        return loss.sum()


class TotalVariationLoss(nn.Module):
    """Anisotropic Total Variation regularisation for 3-D SR volumes.

    TV(x) = Σ_{d,h,w} (|x[d+1]-x[d]| + |x[h+1]-x[h]| + |x[w+1]-x[w]|)

    Applied to the SR output only (not the HR target) as a smoothness
    prior that penalises noise-like high-frequency artefacts.

    Parameters
    ----------
    reduction : ``"mean"`` | ``"sum"``
    weight_aniso : tuple of 3 floats
        Per-axis weights ``(wd, wh, ww)`` for anisotropic spacing.
        Default (1.0, 1.0, 1.0) = isotropic TV.
    """

    def __init__(
        self,
        reduction: str = "mean",
        weight_aniso: tuple = (1.0, 1.0, 1.0),
    ) -> None:
        super().__init__()
        self.reduction = reduction
        self.wd, self.wh, self.ww = weight_aniso

    def forward(self, pred: torch.Tensor, target: torch.Tensor | None = None) -> torch.Tensor:
        """Compute TV on ``pred`` (``target`` is ignored — kept for API consistency)."""
        tv_d = (pred[:, :, 1:, :, :] - pred[:, :, :-1, :, :]).abs()
        tv_h = (pred[:, :, :, 1:, :] - pred[:, :, :, :-1, :]).abs()
        tv_w = (pred[:, :, :, :, 1:] - pred[:, :, :, :, :-1]).abs()

        tv = self.wd * tv_d.mean() + self.wh * tv_h.mean() + self.ww * tv_w.mean()
        if self.reduction == "sum":
            B = pred.shape[0]
            tv = tv * B
        return tv
