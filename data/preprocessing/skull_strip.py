"""Brain extraction (skull stripping) wrapper."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

try:
    import SimpleITK as sitk
except ImportError as exc:
    raise ImportError(
        "SimpleITK is required for skull stripping: pip install SimpleITK"
    ) from exc


def skull_strip(
    volume: np.ndarray,
    voxel_spacing: Optional[np.ndarray] = None,
    method: str = "otsu",
    closing_radius: int = 4,
) -> Tuple[np.ndarray, np.ndarray]:
    """Approximate brain extraction using intensity-based segmentation.

    This is a SimpleITK-based approximation suitable for preprocessing.
    For production use, replace with FSL BET or ANTs antsBrainExtraction.

    Parameters
    ----------
    volume:
        T1 MRI volume ``(D, H, W)``.
    voxel_spacing:
        Voxel size in mm ``(dz, dy, dx)``.
    method:
        ``"otsu"`` — Otsu thresholding + morphological cleanup.
    closing_radius:
        Morphological closing radius (voxels) to fill holes.

    Returns
    -------
    brain : np.ndarray
        Skull-stripped volume (zeros outside brain mask).
    mask : np.ndarray
        Binary brain mask ``(D, H, W)``, dtype uint8.
    """
    spacing = voxel_spacing if voxel_spacing is not None else np.ones(3)
    sitk_img = sitk.GetImageFromArray(volume.astype(np.float32).transpose(2, 1, 0))
    sitk_img.SetSpacing(tuple(float(s) for s in [spacing[2], spacing[1], spacing[0]]))

    if method == "otsu":
        binary = sitk.OtsuThreshold(sitk_img, 0, 1, 256)
    else:
        raise ValueError(f"Unknown skull-stripping method: {method}")

    # Morphological closing to fill holes inside the brain
    closed = sitk.BinaryMorphologicalClosing(binary, [closing_radius] * 3)

    # Keep only the largest connected component (brain)
    labeled = sitk.ConnectedComponent(closed)
    stats = sitk.LabelShapeStatisticsImageFilter()
    stats.Execute(labeled)
    labels = stats.GetLabels()
    if labels:
        largest = max(labels, key=lambda l: stats.GetPhysicalSize(l))
        brain_mask = sitk.BinaryThreshold(labeled, lowerThreshold=largest,
                                          upperThreshold=largest,
                                          insideValue=1, outsideValue=0)
    else:
        brain_mask = closed

    mask_arr = sitk.GetArrayFromImage(brain_mask).transpose(2, 1, 0).astype(np.uint8)
    brain_arr = volume * mask_arr
    return brain_arr.astype(volume.dtype), mask_arr


def bet_strip(
    nifti_path: str,
    output_path: str,
    frac: float = 0.5,
) -> None:
    """Run FSL BET on a NIfTI file (requires FSL to be installed).

    Parameters
    ----------
    nifti_path:
        Input ``.nii.gz`` file.
    output_path:
        Output prefix for BET results.
    frac:
        BET fractional intensity threshold (0 < frac < 1).
    """
    import subprocess
    result = subprocess.run(
        ["bet", nifti_path, output_path, "-f", str(frac), "-g", "0"],
        capture_output=True,
        text=True,
    )
    if result.returncode != 0:
        raise RuntimeError(f"FSL BET failed:\n{result.stderr}")
