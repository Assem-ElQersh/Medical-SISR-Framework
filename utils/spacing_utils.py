"""Voxel spacing resampling utilities."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


def resample_spacing(
    volume: np.ndarray,
    source_spacing: np.ndarray,
    target_spacing: np.ndarray,
    order: int = 1,
) -> np.ndarray:
    """Resample a volume from source to target voxel spacing.

    Parameters
    ----------
    volume : ``(D, H, W)`` numpy array.
    source_spacing : Current voxel sizes in mm ``(dz, dy, dx)``.
    target_spacing : Target voxel sizes in mm.
    order : Interpolation order (1=bilinear, 3=cubic).

    Returns
    -------
    np.ndarray
        Resampled volume.
    """
    scale_factors = source_spacing / target_spacing
    new_shape = tuple(
        max(1, int(round(s * f)))
        for s, f in zip(volume.shape, scale_factors)
    )

    t = torch.from_numpy(volume[np.newaxis, np.newaxis].astype(np.float32))
    mode = "trilinear" if order >= 1 else "nearest"
    out = F.interpolate(t, size=new_shape, mode=mode, align_corners=False)
    return out.squeeze().numpy().astype(volume.dtype)


def compute_output_spacing(
    source_spacing: np.ndarray,
    scale: Tuple[int, int, int],
) -> np.ndarray:
    """Compute the output voxel spacing after SR upsampling.

    Parameters
    ----------
    source_spacing : Input voxel sizes in mm ``(dz, dy, dx)``.
    scale : ``(sd, sh, sw)`` upsampling factors.

    Returns
    -------
    np.ndarray — output spacing in mm.
    """
    sd, sh, sw = scale
    return np.array([
        source_spacing[0] / sd,
        source_spacing[1] / sh,
        source_spacing[2] / sw,
    ], dtype=np.float32)
