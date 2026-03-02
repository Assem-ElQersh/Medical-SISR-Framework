"""N4 bias field correction via SimpleITK."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    import SimpleITK as sitk
except ImportError as exc:
    raise ImportError(
        "SimpleITK is required for bias field correction: pip install SimpleITK"
    ) from exc


def n4_bias_correction(
    volume: np.ndarray,
    voxel_spacing: Optional[np.ndarray] = None,
    mask: Optional[np.ndarray] = None,
    n_iterations: Tuple[int, ...] = (50, 50, 50, 50),
    convergence_threshold: float = 0.001,
    shrink_factor: int = 2,
) -> Tuple[np.ndarray, np.ndarray]:
    """Apply N4 bias field correction (Tustison et al., 2010).

    N4ITK is the standard preprocessing step for structural MRI to remove
    low-frequency intensity inhomogeneities caused by RF coil non-uniformity.

    Parameters
    ----------
    volume:
        Input MRI volume ``(D, H, W)`` in any intensity scale.
    voxel_spacing:
        Voxel sizes in mm ``(dz, dy, dx)``.  Defaults to 1 mm isotropic.
    mask:
        Optional binary foreground mask.  If ``None``, an Otsu mask is
        computed automatically.
    n_iterations:
        Number of iterations per resolution level.
    convergence_threshold:
        Convergence criterion.
    shrink_factor:
        Downsampling factor for faster computation (2 is standard).

    Returns
    -------
    corrected : np.ndarray
        Bias-corrected volume.
    bias_field : np.ndarray
        Estimated bias field (multiplicative).
    """
    spacing = voxel_spacing if voxel_spacing is not None else np.ones(3, dtype=np.float64)

    # SimpleITK uses (W, H, D) convention
    sitk_img = sitk.GetImageFromArray(volume.astype(np.float32).transpose(2, 1, 0))
    sitk_img.SetSpacing(tuple(float(s) for s in [spacing[2], spacing[1], spacing[0]]))

    # Cast to float32
    sitk_img = sitk.Cast(sitk_img, sitk.sitkFloat32)

    if mask is not None:
        sitk_mask = sitk.GetImageFromArray(mask.astype(np.uint8).transpose(2, 1, 0))
        sitk_mask.CopyInformation(sitk_img)
    else:
        sitk_mask = sitk.OtsuThreshold(sitk_img, 0, 1, 200)

    corrector = sitk.N4BiasFieldCorrectionImageFilter()
    corrector.SetMaximumNumberOfIterations(list(n_iterations))
    corrector.SetConvergenceThreshold(convergence_threshold)

    # Shrink for speed
    if shrink_factor > 1:
        shrunk = sitk.Shrink(sitk_img, [shrink_factor] * sitk_img.GetDimension())
        shrunk_mask = sitk.Shrink(sitk_mask, [shrink_factor] * sitk_img.GetDimension())
        corrector.Execute(shrunk, shrunk_mask)
        # Apply the log bias field at full resolution
        log_bias = corrector.GetLogBiasFieldAsImage(sitk_img)
    else:
        corrector.Execute(sitk_img, sitk_mask)
        log_bias = corrector.GetLogBiasFieldAsImage(sitk_img)

    # Reconstruct corrected image
    corrected_sitk = sitk_img / sitk.Exp(log_bias)
    corrected = sitk.GetArrayFromImage(corrected_sitk).transpose(2, 1, 0)

    bias_field = sitk.GetArrayFromImage(sitk.Exp(log_bias)).transpose(2, 1, 0)
    return corrected.astype(volume.dtype), bias_field.astype(np.float32)


def apply_bias_field(
    volume: np.ndarray, bias_field: np.ndarray
) -> np.ndarray:
    """Divide a volume by a pre-estimated bias field."""
    return (volume / (bias_field + 1e-8)).astype(volume.dtype)
