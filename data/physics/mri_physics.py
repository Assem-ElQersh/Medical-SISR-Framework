"""MRI physics simulation: Rician noise and k-space undersampling."""
from __future__ import annotations

from typing import Optional, Tuple, Union

import numpy as np
import torch


# ---------------------------------------------------------------------------
# Rician noise
# ---------------------------------------------------------------------------

def add_rician_noise(
    volume: np.ndarray,
    snr: float = 20.0,
    sigma: Optional[float] = None,
) -> np.ndarray:
    """Add Rician noise to a magnitude MRI volume.

    Rician noise is the noise model for magnitude MRI images.  It arises
    from taking the magnitude of a complex Gaussian random field:

        M = |x + η_real + i·η_imag|,  η ~ N(0, σ²)

    where ``x`` is the true signal.

    Parameters
    ----------
    volume:
        Real-valued magnitude image ``(D, H, W)``.
    snr:
        Target signal-to-noise ratio (used when ``sigma`` is ``None``).
    sigma:
        If provided, directly set noise standard deviation.

    Returns
    -------
    np.ndarray
        Noisy magnitude image, same shape and dtype.
    """
    vol = volume.astype(np.float64)
    if sigma is None:
        sig_level = np.percentile(vol, 95)
        sigma = sig_level / snr if snr > 0 else 1.0

    real_noise = np.random.randn(*vol.shape) * sigma
    imag_noise = np.random.randn(*vol.shape) * sigma
    noisy = np.sqrt((vol + real_noise) ** 2 + imag_noise ** 2)
    return noisy.astype(volume.dtype)


# ---------------------------------------------------------------------------
# k-space undersampling
# ---------------------------------------------------------------------------

def simulate_kspace_undersampling(
    volume: np.ndarray,
    acceleration: float = 4.0,
    mask_type: str = "random",
    center_fraction: float = 0.08,
    seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Simulate k-space undersampling as in fastMRI.

    Applies 2-D undersampling mask per slice (operates on HW plane).

    Parameters
    ----------
    volume:
        Magnitude image ``(D, H, W)``.
    acceleration:
        Undersampling factor (e.g. 4 → retain 25 % of k-space lines).
    mask_type:
        ``"random"`` | ``"equispaced"`` | ``"radial"``.
    center_fraction:
        Fraction of low-frequency (central) lines always retained.
    seed:
        Random seed.

    Returns
    -------
    undersampled : np.ndarray
        RSS-reconstructed image from undersampled k-space.
    mask : np.ndarray
        Boolean sampling mask ``(W,)`` (line mask, broadcast over slices).
    """
    rng = np.random.default_rng(seed)
    D, H, W = volume.shape
    n_lines = W
    n_center = max(1, int(n_lines * center_fraction))
    center_start = (n_lines - n_center) // 2

    target_lines = max(1, int(n_lines / acceleration))
    n_outer = max(0, target_lines - n_center)

    if mask_type == "random":
        outer_idx = np.concatenate([
            np.arange(0, center_start),
            np.arange(center_start + n_center, n_lines),
        ])
        chosen = rng.choice(outer_idx, size=min(n_outer, len(outer_idx)),
                            replace=False)
        mask = np.zeros(n_lines, dtype=bool)
        mask[center_start:center_start + n_center] = True
        mask[chosen] = True

    elif mask_type == "equispaced":
        stride = max(1, int(n_lines / target_lines))
        mask = np.zeros(n_lines, dtype=bool)
        mask[center_start:center_start + n_center] = True
        mask[::stride] = True

    elif mask_type == "radial":
        # Radial (spoke) mask — select lines at angular offsets
        mask = np.zeros(n_lines, dtype=bool)
        angles = np.linspace(0, np.pi, target_lines, endpoint=False)
        for a in angles:
            idx = int(round(n_lines / 2 + (n_lines / 2 - 1) * np.cos(a)))
            idx = np.clip(idx, 0, n_lines - 1)
            mask[idx] = True
    else:
        raise ValueError(f"Unknown mask type: {mask_type}")

    # Apply undersampling slice by slice
    out = np.zeros_like(volume)
    for d in range(D):
        ksp = np.fft.fftshift(np.fft.fft2(volume[d]))  # (H, W)
        ksp_u = ksp * mask[np.newaxis, :]               # zero lines
        recon = np.abs(np.fft.ifft2(np.fft.ifftshift(ksp_u)))
        out[d] = recon.astype(volume.dtype)

    return out, mask


# ---------------------------------------------------------------------------
# Forward model for k-space SR loss
# ---------------------------------------------------------------------------

def mri_forward_model(
    volume: torch.Tensor,
    mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    """Compute observed k-space from a volume for data-consistency loss.

    Parameters
    ----------
    volume:
        ``(B, 1, D, H, W)`` complex-magnitude image.
    mask:
        ``(B, W)`` or ``(W,)`` boolean mask.

    Returns
    -------
    torch.Tensor
        2-D FFT applied to each (H, W) slice, masked.
    """
    ksp = torch.fft.fftshift(
        torch.fft.fft2(volume, norm="ortho"), dim=(-2, -1)
    )
    if mask is not None:
        while mask.dim() < ksp.dim():
            mask = mask.unsqueeze(0)
        ksp = ksp * mask.to(dtype=ksp.dtype)
    return ksp
