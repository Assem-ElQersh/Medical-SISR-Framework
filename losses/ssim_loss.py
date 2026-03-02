"""SSIM and MS-SSIM losses for 3-D medical volumes."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _gaussian_kernel_3d(window_size: int, sigma: float) -> torch.Tensor:
    coords = torch.arange(window_size, dtype=torch.float32) - window_size // 2
    g = torch.exp(-coords ** 2 / (2 * sigma ** 2))
    g /= g.sum()
    k3d = torch.einsum("i,j,k->ijk", g, g, g)
    return k3d / k3d.sum()


def ssim_3d(
    x: torch.Tensor,
    y: torch.Tensor,
    window_size: int = 7,
    sigma: float = 1.5,
    data_range: float = 1.0,
    C1: float = 0.01 ** 2,
    C2: float = 0.03 ** 2,
) -> torch.Tensor:
    """Compute 3-D SSIM between x and y of shape (B, 1, D, H, W)."""
    B, C = x.shape[:2]
    kernel = _gaussian_kernel_3d(window_size, sigma).to(x.device)
    kernel = kernel[None, None].expand(C, 1, window_size, window_size, window_size)
    pad = window_size // 2

    def conv(t):
        return F.conv3d(t, kernel, padding=pad, groups=C)

    mu_x = conv(x)
    mu_y = conv(y)
    mu_x2, mu_y2, mu_xy = mu_x ** 2, mu_y ** 2, mu_x * mu_y
    sigma_x2 = conv(x * x) - mu_x2
    sigma_y2 = conv(y * y) - mu_y2
    sigma_xy = conv(x * y) - mu_xy

    C1 = (C1 * data_range) ** 2 if C1 < 1 else C1
    C2 = (C2 * data_range) ** 2 if C2 < 1 else C2

    num = (2 * mu_xy + C1) * (2 * sigma_xy + C2)
    den = (mu_x2 + mu_y2 + C1) * (sigma_x2 + sigma_y2 + C2)
    return (num / den).mean()


class SSIMLoss(nn.Module):
    """1 - SSIM as a differentiable loss."""

    def __init__(
        self,
        window_size: int = 7,
        sigma: float = 1.5,
        data_range: float = 1.0,
    ) -> None:
        super().__init__()
        self.window_size = window_size
        self.sigma = sigma
        self.data_range = data_range

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        return 1.0 - ssim_3d(pred, target, self.window_size, self.sigma,
                              self.data_range)


class MSSSIMLoss(nn.Module):
    """Multi-Scale SSIM loss for 3-D volumes."""

    def __init__(
        self,
        scales: int = 3,
        weights: list = None,
        data_range: float = 1.0,
    ) -> None:
        super().__init__()
        self.scales = scales
        self.weights = weights or [0.448, 0.284, 0.268][:scales]
        self.data_range = data_range

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = 0.0
        for i, w in enumerate(self.weights):
            loss += w * (1.0 - ssim_3d(pred, target, data_range=self.data_range))
            if i < self.scales - 1:
                pred = F.avg_pool3d(pred, 2)
                target = F.avg_pool3d(target, 2)
        return loss
