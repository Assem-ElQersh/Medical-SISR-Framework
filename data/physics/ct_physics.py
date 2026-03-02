"""CT physics simulation: Poisson noise on projection domain + beam hardening."""
from __future__ import annotations

from typing import Optional, Tuple

import numpy as np


def add_ct_noise(
    volume_hu: np.ndarray,
    I0: float = 1e5,
    mu_water: float = 0.0192,
    add_electronic_noise: bool = True,
    electronic_sigma: float = 5.0,
) -> np.ndarray:
    """Simulate CT acquisition noise on a volume in Hounsfield Units.

    The forward model is::

        I = I0 · exp(−μ · t)
        y ~ Poisson(I)
        HU_noisy = (μ_noisy − μ_water) / μ_water × 1000

    Parameters
    ----------
    volume_hu:
        Input CT volume in HU ``(D, H, W)``.
    I0:
        Incident photon count (dose level).  Higher → less noise.
    mu_water:
        Linear attenuation coefficient of water (mm⁻¹).
    add_electronic_noise:
        Add Gaussian electronic readout noise.
    electronic_sigma:
        Sigma for electronic noise (HU).

    Returns
    -------
    np.ndarray
        Noisy CT volume in HU.
    """
    # Convert HU → linear attenuation
    mu = (volume_hu / 1000.0 + 1.0) * mu_water

    # Simulate transmitted intensity
    mu_clipped = np.clip(mu, 0, None)
    I = I0 * np.exp(-mu_clipped)

    # Add Poisson noise
    I_noisy = np.random.poisson(np.maximum(I, 0)).astype(np.float64)
    I_noisy = np.maximum(I_noisy, 1)  # avoid log(0)

    # Reconstruct attenuation
    mu_recon = -np.log(I_noisy / I0)

    # Convert back to HU
    hu_noisy = (mu_recon / mu_water - 1.0) * 1000.0

    if add_electronic_noise:
        hu_noisy = hu_noisy + np.random.randn(*hu_noisy.shape) * electronic_sigma

    return hu_noisy.astype(volume_hu.dtype)


def beam_hardening_correction(
    sinogram: np.ndarray,
    spectrum_energies: Optional[np.ndarray] = None,
    spectrum_weights: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Apply a polynomial beam-hardening correction to a sinogram.

    Polychromatic X-ray spectra cause low-frequency cupping artefacts
    because low-energy photons are preferentially absorbed.  This
    function applies the standard second-order polynomial correction:

        p_corrected = a1·p + a2·p²

    Parameters
    ----------
    sinogram:
        Projection data of shape ``(views, detectors)``.
    spectrum_energies:
        Optional energy bins (keV) for a full polychromatic simulation.
    spectrum_weights:
        Spectral weights for each energy bin.

    Returns
    -------
    np.ndarray
        Corrected sinogram.
    """
    if spectrum_energies is not None and spectrum_weights is not None:
        # Full polychromatic simulation
        return _polychromatic_bhc(sinogram, spectrum_energies, spectrum_weights)

    # Simple polynomial correction (Schneider 1996)
    a1 = 1.0
    a2 = -0.15
    p = sinogram.copy().astype(np.float64)
    return (a1 * p + a2 * p ** 2).astype(sinogram.dtype)


def _polychromatic_bhc(
    sinogram: np.ndarray,
    energies: np.ndarray,
    weights: np.ndarray,
) -> np.ndarray:
    """Polychromatic beam-hardening correction via effective-energy model."""
    E_eff = float(np.sum(energies * weights) / np.sum(weights))
    # Approximate: scale sinogram by ratio of mono to effective energy
    # μ(E) ∝ E^(-3) for photoelectric domain
    E_mono = 70.0  # reference mono energy (keV)
    scale = (E_mono / E_eff) ** (-3.0 / 3.0)
    return (sinogram * scale).astype(sinogram.dtype)
