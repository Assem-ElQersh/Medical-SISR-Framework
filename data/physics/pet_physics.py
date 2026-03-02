"""PET physics simulation: Poisson noise, scatter, and PSF blurring."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter


def add_pet_noise(
    volume: np.ndarray,
    dose_fraction: float = 0.1,
    background_fraction: float = 0.1,
) -> np.ndarray:
    """Simulate low-dose PET acquisition noise.

    The forward model is::

        y ~ Poisson(d · x + b)

    where ``d`` is the dose fraction (< 1 → low dose) and
    ``b`` is a constant background due to scatter and randoms.

    Parameters
    ----------
    volume:
        High-dose PET image (linear activity units).
    dose_fraction:
        Fraction of the full dose (0 < dose_fraction ≤ 1).
    background_fraction:
        Background counts as a fraction of mean volume intensity.

    Returns
    -------
    np.ndarray
        Simulated low-dose noisy PET image.
    """
    vol = np.maximum(volume, 0.0).astype(np.float64)
    bg = vol.mean() * background_fraction
    expected = dose_fraction * vol + bg
    expected = np.maximum(expected, 1e-8)
    counts = np.random.poisson(expected).astype(np.float64)
    # Rescale back to original activity units
    recon = (counts - bg * dose_fraction) / (dose_fraction + 1e-8)
    return np.maximum(recon, 0).astype(volume.dtype)


def simulate_pet_scatter(
    volume: np.ndarray,
    scatter_fraction: float = 0.3,
    sigma_mm: float = 10.0,
    voxel_size_mm: float = 2.0,
) -> np.ndarray:
    """Add scattered coincidences and random background to PET data.

    Parameters
    ----------
    volume:
        True coincidences image.
    scatter_fraction:
        Fraction of total counts due to scatter.
    sigma_mm:
        Spatial sigma of scatter distribution (mm).
    voxel_size_mm:
        Voxel size to convert mm → voxels.

    Returns
    -------
    np.ndarray
        Volume with scatter added.
    """
    sigma_vox = sigma_mm / voxel_size_mm
    scatter = gaussian_filter(volume.astype(np.float64), sigma=sigma_vox)
    # Normalise scatter to the requested fraction
    total = volume.sum()
    if total > 0:
        scatter_scale = scatter_fraction * total / (scatter.sum() + 1e-8)
        scatter *= scatter_scale
    return (volume + scatter).astype(volume.dtype)


def pet_psf_blur(
    volume: np.ndarray,
    fwhm_mm: float = 5.0,
    voxel_size_mm: float = 2.0,
) -> np.ndarray:
    """Blur a PET image with the scanner PSF (Gaussian approximation).

    Parameters
    ----------
    volume:
        Noiseless PET image.
    fwhm_mm:
        Full-width at half-maximum of the scanner PSF (mm).
    voxel_size_mm:
        Isotropic voxel size in mm.

    Returns
    -------
    np.ndarray
        Blurred PET image.
    """
    sigma_vox = (fwhm_mm / voxel_size_mm) / (2.0 * np.sqrt(2.0 * np.log(2.0)))
    return gaussian_filter(volume.astype(np.float64), sigma=sigma_vox).astype(volume.dtype)
