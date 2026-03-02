"""PSF simulation for fluorescence microscopy and optical systems."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import convolve


def gaussian_psf_3d(
    sigma_z: float = 3.0,
    sigma_xy: float = 1.0,
    size: int = 15,
) -> np.ndarray:
    """3-D Gaussian PSF (isotropic Gaussian approximation).

    Models the PSF of a widefield fluorescence microscope with
    different axial (z) and lateral (xy) resolutions.

    Parameters
    ----------
    sigma_z:
        Standard deviation in the z (axial) direction (voxels).
    sigma_xy:
        Standard deviation in the xy (lateral) directions (voxels).
    size:
        Kernel side length (voxels).  Must be odd.

    Returns
    -------
    np.ndarray
        Normalised 3-D PSF kernel of shape ``(size, size, size)``.
    """
    if size % 2 == 0:
        size += 1
    half = size // 2
    z = np.arange(-half, half + 1, dtype=np.float64)
    y = np.arange(-half, half + 1, dtype=np.float64)
    x = np.arange(-half, half + 1, dtype=np.float64)
    ZZ, YY, XX = np.meshgrid(z, y, x, indexing="ij")
    kernel = np.exp(
        -(ZZ ** 2) / (2 * sigma_z ** 2)
        - (YY ** 2) / (2 * sigma_xy ** 2)
        - (XX ** 2) / (2 * sigma_xy ** 2)
    )
    kernel /= kernel.sum()
    return kernel.astype(np.float32)


def airy_psf_2d(
    radius_px: float = 3.0,
    size: int = 31,
) -> np.ndarray:
    """2-D Airy disk PSF for widefield microscopy (lateral plane).

    Parameters
    ----------
    radius_px:
        Airy disk radius in pixels.
    size:
        Kernel side length.

    Returns
    -------
    np.ndarray
        Normalised 2-D PSF kernel ``(size, size)``.
    """
    from scipy.special import j1
    if size % 2 == 0:
        size += 1
    half = size // 2
    y = np.arange(-half, half + 1, dtype=np.float64)
    x = np.arange(-half, half + 1, dtype=np.float64)
    YY, XX = np.meshgrid(y, x, indexing="ij")
    r = np.sqrt(YY ** 2 + XX ** 2) / (radius_px + 1e-8) * math.pi
    psf = np.where(r == 0, 1.0, (2.0 * j1(r) / r) ** 2)
    psf /= psf.sum()
    return psf.astype(np.float32)


def gibson_lanni_psf(
    n_z: int = 64,
    n_xy: int = 31,
    NA: float = 1.4,
    wavelength_nm: float = 520.0,
    voxel_z_nm: float = 200.0,
    voxel_xy_nm: float = 100.0,
) -> np.ndarray:
    """Simplified Gibson-Lanni PSF model for confocal microscopy.

    Uses the paraxial approximation for the 3-D PSF:

        h(z, ρ) = |FT{ A(u) · exp(i·W(u, z)) }|²

    where ``W`` is the wavefront aberration function.  This implementation
    uses a Gaussian approximation calibrated to the Gibson-Lanni defocus
    function.

    Returns
    -------
    np.ndarray
        PSF kernel of shape ``(n_z, n_xy, n_xy)``.
    """
    # Axial sigma from NA and wavelength (empirical approximation)
    lambda_um = wavelength_nm / 1000.0
    sigma_xy_px = (0.61 * lambda_um / NA) / (voxel_xy_nm / 1000.0)
    sigma_z_px = (2.0 * lambda_um / (NA ** 2)) / (voxel_z_nm / 1000.0)
    return gaussian_psf_3d(sigma_z=sigma_z_px, sigma_xy=sigma_xy_px,
                           size=max(n_z, n_xy))[:n_z, :n_xy, :n_xy]


def apply_psf(
    volume: np.ndarray,
    psf: np.ndarray,
    noise_type: str = "gaussian",
    noise_level: float = 0.02,
) -> np.ndarray:
    """Convolve a volume with a PSF kernel and add noise.

    Forward model: ``y = PSF ⊛ x + η``

    Parameters
    ----------
    volume:
        Input volume ``(D, H, W)`` or 2-D image ``(H, W)``.
    psf:
        PSF kernel (same ndim as volume).
    noise_type:
        ``"gaussian"`` | ``"poisson"`` | ``"none"``.
    noise_level:
        Sigma for Gaussian noise or photon count scale for Poisson.

    Returns
    -------
    np.ndarray
        Degraded observation.
    """
    if psf.ndim == 2 and volume.ndim == 3:
        # Apply 2-D PSF slice-wise
        out = np.stack(
            [convolve(volume[d], psf, mode="reflect") for d in range(volume.shape[0])],
            axis=0,
        )
    else:
        out = convolve(volume, psf, mode="reflect")

    if noise_type == "gaussian":
        out = out + np.random.randn(*out.shape).astype(np.float32) * noise_level
    elif noise_type == "poisson":
        scale = 1.0 / (noise_level + 1e-8)
        out = np.random.poisson(np.maximum(out * scale, 0)).astype(np.float64) / scale

    return out.astype(volume.dtype)
