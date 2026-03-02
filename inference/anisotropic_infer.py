"""Anisotropic voxel spacing handling for inference."""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from .sliding_window import sliding_window_inference


class AnisotropicInference:
    """Handles anisotropic voxel spacing in medical SR inference.

    Strategy:
    1. If the model scale matches the anisotropy (e.g. scale_z=4 for
       1×1×4mm → 1mm isotropic), run directly.
    2. Otherwise, resample the volume to isotropic spacing first, apply SR,
       then resample the output back to the target spacing.

    Parameters
    ----------
    model : SR model (callable).
    scale : ``(sd, sh, sw)`` upsampling factors.
    patch_size : Sliding window patch size.
    overlap : Overlap fraction.
    device : Inference device.
    """

    def __init__(
        self,
        model: Callable,
        scale: Tuple[int, int, int],
        patch_size: int = 32,
        overlap: float = 0.5,
        device: Optional[torch.device] = None,
    ) -> None:
        self.model = model
        self.scale = scale
        self.patch_size = patch_size
        self.overlap = overlap
        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu"
        )

    def infer(
        self,
        volume: torch.Tensor,
        source_spacing: np.ndarray,
        target_spacing: Optional[np.ndarray] = None,
    ) -> Tuple[torch.Tensor, np.ndarray]:
        """Run SR on a volume, returning output at target spacing.

        Parameters
        ----------
        volume : ``(1, 1, D, H, W)`` LR tensor.
        source_spacing : Voxel sizes in mm ``(dz, dy, dx)``.
        target_spacing :
            Desired output voxel sizes.  Defaults to
            ``source_spacing / scale``.

        Returns
        -------
        sr_volume : ``(1, 1, D_out, H_out, W_out)``
        output_spacing : actual output voxel spacing in mm.
        """
        sd, sh, sw = self.scale
        if target_spacing is None:
            target_spacing = np.array([
                source_spacing[0] / sd,
                source_spacing[1] / sh,
                source_spacing[2] / sw,
            ])

        sr = sliding_window_inference(
            volume,
            self.model,
            patch_size=self.patch_size,
            scale=self.scale,
            overlap=self.overlap,
            device=self.device,
        )

        # If model upsampled to intermediate spacing, resample to target
        intermediate_spacing = np.array([
            source_spacing[0] / sd,
            source_spacing[1] / sh,
            source_spacing[2] / sw,
        ])
        if not np.allclose(intermediate_spacing, target_spacing, rtol=0.01):
            scale_factor = intermediate_spacing / target_spacing
            sr = F.interpolate(
                sr,
                scale_factor=tuple(float(s) for s in scale_factor),
                mode="trilinear",
                align_corners=False,
            )

        return sr, target_spacing
