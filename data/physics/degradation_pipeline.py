"""Composable medical degradation pipeline."""
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from .mri_physics import add_rician_noise, simulate_kspace_undersampling
from .ct_physics import add_ct_noise
from .pet_physics import add_pet_noise, pet_psf_blur
from .psf_simulation import gaussian_psf_3d, apply_psf


class MedicalDegradationPipeline:
    """Composable forward degradation model for medical SR.

    Constructs a modality-specific degradation pipeline from a list of
    named steps.  Each step is a callable ``(volume, rng) → volume``.

    Parameters
    ----------
    steps:
        Ordered list of degradation callables.

    Example::

        pipeline = MedicalDegradationPipeline.for_mri(snr=25)
        lr = pipeline(hr_volume)
    """

    def __init__(self, steps: List[Callable]) -> None:
        self.steps = steps

    def __call__(
        self,
        volume: np.ndarray,
        scale: Tuple[int, int, int] = (4, 1, 1),
    ) -> np.ndarray:
        """Apply the full degradation pipeline and downsample.

        Parameters
        ----------
        volume:
            HR volume ``(D, H, W)``.
        scale:
            ``(sd, sh, sw)`` downsampling factors applied after physics
            degradation.
        """
        out = volume.copy().astype(np.float32)
        for step in self.steps:
            out = step(out)
        return self._downsample(out, scale)

    # ------------------------------------------------------------------
    # Factory methods
    # ------------------------------------------------------------------

    @classmethod
    def for_mri(
        cls,
        snr: float = 20.0,
        kspace_acceleration: float = 1.0,
    ) -> "MedicalDegradationPipeline":
        """MRI degradation: optional k-space undersampling + Rician noise."""
        steps: List[Callable] = []
        if kspace_acceleration > 1.0:
            steps.append(
                lambda v: simulate_kspace_undersampling(
                    v, acceleration=kspace_acceleration
                )[0]
            )
        steps.append(lambda v: add_rician_noise(v, snr=snr))
        return cls(steps)

    @classmethod
    def for_ct(
        cls,
        I0: float = 1e5,
    ) -> "MedicalDegradationPipeline":
        """CT degradation: Poisson noise on projection domain."""
        return cls([lambda v: add_ct_noise(v, I0=I0)])

    @classmethod
    def for_pet(
        cls,
        dose_fraction: float = 0.1,
        fwhm_mm: float = 5.0,
    ) -> "MedicalDegradationPipeline":
        """PET: PSF blur + low-dose Poisson noise + scatter."""
        return cls([
            lambda v: pet_psf_blur(v, fwhm_mm=fwhm_mm),
            lambda v: add_pet_noise(v, dose_fraction=dose_fraction),
        ])

    @classmethod
    def for_microscopy(
        cls,
        sigma_z: float = 3.0,
        sigma_xy: float = 1.0,
        noise_level: float = 0.02,
        noise_type: str = "poisson",
    ) -> "MedicalDegradationPipeline":
        """Microscopy: PSF convolution + Poisson photon noise."""
        psf = gaussian_psf_3d(sigma_z=sigma_z, sigma_xy=sigma_xy)
        return cls([
            lambda v: apply_psf(v, psf, noise_type=noise_type,
                                noise_level=noise_level)
        ])

    @classmethod
    def for_oct(
        cls,
        snr: float = 25.0,
        speckle_strength: float = 0.1,
    ) -> "MedicalDegradationPipeline":
        """OCT: multiplicative speckle noise + Gaussian noise."""
        def speckle(v):
            spk = 1.0 + speckle_strength * np.random.randn(*v.shape).astype(np.float32)
            return v * np.abs(spk)
        return cls([
            speckle,
            lambda v: add_rician_noise(v, snr=snr),
        ])

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @staticmethod
    def _downsample(
        volume: np.ndarray, scale: Tuple[int, int, int]
    ) -> np.ndarray:
        import torch
        import torch.nn.functional as F
        sd, sh, sw = scale
        if sd == 1 and sh == 1 and sw == 1:
            return volume
        t = torch.from_numpy(volume[np.newaxis, np.newaxis]).float()
        D, H, W = volume.shape
        out = F.interpolate(
            t,
            size=(max(1, D // sd), max(1, H // sh), max(1, W // sw)),
            mode="trilinear",
            align_corners=False,
        )
        return out.squeeze().numpy().astype(volume.dtype)
