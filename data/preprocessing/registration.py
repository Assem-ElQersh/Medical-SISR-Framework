"""Image registration using SimpleITK (and optional ANTs wrapper)."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    import SimpleITK as sitk
except ImportError as exc:
    raise ImportError(
        "SimpleITK is required for registration: pip install SimpleITK"
    ) from exc


def register_volumes(
    fixed: np.ndarray,
    moving: np.ndarray,
    fixed_spacing: Optional[np.ndarray] = None,
    moving_spacing: Optional[np.ndarray] = None,
    transform_type: str = "rigid",
    metric: str = "mattes_mi",
) -> Tuple[np.ndarray, sitk.Transform]:
    """Register ``moving`` to ``fixed`` using SimpleITK.

    Parameters
    ----------
    fixed / moving:
        Volumes ``(D, H, W)`` in float32.
    fixed_spacing / moving_spacing:
        Voxel sizes in mm ``(dz, dy, dx)``.
    transform_type:
        ``"rigid"`` | ``"affine"`` | ``"bspline"``.
    metric:
        ``"mattes_mi"`` (mutual information) | ``"mse"``.

    Returns
    -------
    registered : np.ndarray
        ``moving`` resampled to ``fixed`` space.
    transform : sitk.Transform
        The estimated registration transform.
    """
    f_sp = fixed_spacing if fixed_spacing is not None else np.ones(3)
    m_sp = moving_spacing if moving_spacing is not None else np.ones(3)

    sitk_fixed = _to_sitk(fixed, f_sp)
    sitk_moving = _to_sitk(moving, m_sp)

    registration = sitk.ImageRegistrationMethod()

    # Metric
    if metric == "mattes_mi":
        registration.SetMetricAsMattesMutualInformation(numberOfHistogramBins=50)
    elif metric == "mse":
        registration.SetMetricAsMeanSquares()
    else:
        raise ValueError(f"Unknown metric: {metric}")

    registration.SetMetricSamplingStrategy(registration.RANDOM)
    registration.SetMetricSamplingPercentage(0.01)
    registration.SetInterpolator(sitk.sitkLinear)
    registration.SetOptimizerAsGradientDescent(
        learningRate=1.0, numberOfIterations=200,
        convergenceMinimumValue=1e-6, convergenceWindowSize=10,
    )
    registration.SetOptimizerScalesFromPhysicalShift()

    if transform_type == "rigid":
        initial_transform = sitk.CenteredTransformInitializer(
            sitk_fixed, sitk_moving,
            sitk.Euler3DTransform(),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )
        registration.SetInitialTransform(initial_transform, inPlace=False)
    elif transform_type == "affine":
        initial_transform = sitk.CenteredTransformInitializer(
            sitk_fixed, sitk_moving,
            sitk.AffineTransform(3),
            sitk.CenteredTransformInitializerFilter.GEOMETRY,
        )
        registration.SetInitialTransform(initial_transform, inPlace=False)
    elif transform_type == "bspline":
        transform_domain_mesh_size = [8] * sitk_fixed.GetDimension()
        initial_transform = sitk.BSplineTransformInitializer(
            sitk_fixed, transform_domain_mesh_size
        )
        registration.SetInitialTransform(initial_transform, inPlace=True)
    else:
        raise ValueError(f"Unknown transform type: {transform_type}")

    final_transform = registration.Execute(sitk_fixed, sitk_moving)

    resampled = sitk.Resample(
        sitk_moving, sitk_fixed, final_transform,
        sitk.sitkLinear, 0.0, sitk_moving.GetPixelID(),
    )
    registered = sitk.GetArrayFromImage(resampled).transpose(2, 1, 0)
    return registered.astype(moving.dtype), final_transform


def resample_to_reference(
    volume: np.ndarray,
    source_spacing: np.ndarray,
    target_spacing: np.ndarray,
    interpolation: str = "linear",
) -> np.ndarray:
    """Resample a volume to a new voxel spacing.

    Parameters
    ----------
    volume:
        Input ``(D, H, W)``.
    source_spacing:
        Current voxel sizes in mm ``(dz, dy, dx)``.
    target_spacing:
        Desired voxel sizes in mm.
    interpolation:
        ``"linear"`` | ``"nearest"`` | ``"bspline"``.

    Returns
    -------
    np.ndarray
        Resampled volume.
    """
    sitk_vol = _to_sitk(volume, source_spacing)

    scale = source_spacing / target_spacing
    new_size = [
        int(round(volume.shape[2] * scale[2])),  # W
        int(round(volume.shape[1] * scale[1])),  # H
        int(round(volume.shape[0] * scale[0])),  # D
    ]
    interp = {
        "linear": sitk.sitkLinear,
        "nearest": sitk.sitkNearestNeighbor,
        "bspline": sitk.sitkBSpline,
    }.get(interpolation, sitk.sitkLinear)

    reference = sitk.Image(new_size, sitk.sitkFloat32)
    reference.SetSpacing([float(target_spacing[2]),
                           float(target_spacing[1]),
                           float(target_spacing[0])])
    reference.SetOrigin(sitk_vol.GetOrigin())
    reference.SetDirection(sitk_vol.GetDirection())

    resampled = sitk.Resample(sitk_vol, reference, sitk.Transform(), interp, 0.0)
    out = sitk.GetArrayFromImage(resampled).transpose(2, 1, 0)
    return out.astype(volume.dtype)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _to_sitk(volume: np.ndarray, spacing: np.ndarray) -> sitk.Image:
    img = sitk.GetImageFromArray(volume.astype(np.float32).transpose(2, 1, 0))
    img.SetSpacing([float(spacing[2]), float(spacing[1]), float(spacing[0])])
    return img
