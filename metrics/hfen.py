"""HFEN: High-Frequency Error Norm — measures fine structure preservation."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def _log_of_gaussian_3d(size: int = 15, sigma: float = 1.5) -> torch.Tensor:
    """3-D Laplacian of Gaussian (LoG) kernel."""
    half = size // 2
    coords = torch.arange(-half, half + 1, dtype=torch.float32)
    ZZ, YY, XX = torch.meshgrid(coords, coords, coords, indexing="ij")
    r2 = XX ** 2 + YY ** 2 + ZZ ** 2
    sigma2 = sigma ** 2
    log_k = -(1 - r2 / (2 * sigma2)) * torch.exp(-r2 / (2 * sigma2))
    log_k -= log_k.mean()
    return log_k / log_k.abs().sum()


def hfen(
    pred: torch.Tensor,
    target: torch.Tensor,
    sigma: float = 1.5,
    kernel_size: int = 15,
) -> float:
    """High-Frequency Error Norm.

    HFEN = ‖LoG(pred) - LoG(target)‖_F / ‖LoG(target)‖_F

    Measures how well fine structures (edges, textures) are preserved.
    A lower value indicates better high-frequency fidelity.

    Parameters
    ----------
    pred, target : ``(B, C, D, H, W)``.

    Returns
    -------
    float — mean HFEN over the batch.
    """
    B, C = pred.shape[:2]
    kernel = _log_of_gaussian_3d(kernel_size, sigma).to(pred.device)
    kernel = kernel[None, None].expand(C, 1, kernel_size, kernel_size, kernel_size)
    pad = kernel_size // 2

    pred_hf = F.conv3d(pred, kernel, padding=pad, groups=C)
    tgt_hf = F.conv3d(target, kernel, padding=pad, groups=C)

    diff_norm = (pred_hf - tgt_hf).pow(2).reshape(B, -1).sum(dim=1).sqrt()
    tgt_norm = tgt_hf.pow(2).reshape(B, -1).sum(dim=1).sqrt().clamp(min=1e-8)
    return float((diff_norm / tgt_norm).mean())
