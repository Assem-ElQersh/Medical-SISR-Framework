"""NIfTI file I/O using nibabel."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    import nibabel as nib
except ImportError as exc:
    raise ImportError("nibabel is required: pip install nibabel") from exc


def load_nifti(
    path: str | Path,
    dtype: type = np.float32,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Load a NIfTI (.nii / .nii.gz) file.

    Returns
    -------
    volume : np.ndarray
        Shape ``(D, H, W)`` with axes reoriented to RAS+.
    affine : np.ndarray
        4×4 voxel-to-world affine matrix.
    voxel_spacing : np.ndarray
        Voxel sizes in mm, shape ``(3,)``.
    """
    img = nib.load(str(path))
    # Reorient to canonical RAS+ so D/H/W axes are consistent
    img = nib.as_closest_canonical(img)
    volume = np.asarray(img.dataobj, dtype=dtype)
    # NIfTI stores as (x, y, z) = (W, H, D) → transpose to (D, H, W)
    volume = volume.transpose(2, 1, 0)
    affine = img.affine.astype(np.float64)
    voxel_spacing = np.array(img.header.get_zooms()[:3], dtype=np.float32)
    return volume, affine, voxel_spacing


def save_nifti(
    volume: np.ndarray,
    affine: np.ndarray,
    path: str | Path,
    voxel_spacing: Optional[np.ndarray] = None,
) -> None:
    """Save a volume ``(D, H, W)`` as a NIfTI file.

    Parameters
    ----------
    volume:
        3-D numpy array ``(D, H, W)``.
    affine:
        4×4 affine matrix.
    path:
        Output file path (will be gzipped if ends with ``.nii.gz``).
    voxel_spacing:
        If provided, override voxel spacing in the header (mm).
    """
    vol = volume.transpose(2, 1, 0)  # (D, H, W) → (W, H, D) for NIfTI
    img = nib.Nifti1Image(vol.astype(np.float32), affine)
    if voxel_spacing is not None:
        img.header.set_zooms(tuple(voxel_spacing))
    nib.save(img, str(path))
