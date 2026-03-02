"""SNR and CNR metrics for MRI/CT volumes."""
from __future__ import annotations

from typing import Optional
import torch


def snr_3d(
    volume: torch.Tensor,
    signal_mask: Optional[torch.Tensor] = None,
    noise_mask: Optional[torch.Tensor] = None,
) -> float:
    """Signal-to-Noise Ratio for 3-D MRI/CT volumes.

    SNR = mean_signal / std_noise

    Parameters
    ----------
    volume : ``(B, 1, D, H, W)`` or ``(1, D, H, W)``.
    signal_mask : Binary mask of signal ROI (brain, organ, etc.).
    noise_mask : Binary mask of noise region (background).

    If no masks provided, uses foreground (>10th percentile) as signal
    and background as noise.

    Returns
    -------
    float — SNR value.
    """
    if volume.dim() == 4:
        volume = volume.unsqueeze(0)
    B = volume.shape[0]
    snrs = []
    for b in range(B):
        vol = volume[b, 0]
        if signal_mask is not None and noise_mask is not None:
            sig = vol[signal_mask[b, 0] > 0]
            noise = vol[noise_mask[b, 0] > 0]
        else:
            threshold = float(torch.quantile(vol.flatten(), 0.1))
            sig = vol[vol > threshold]
            noise = vol[vol <= threshold]

        if len(noise) < 2:
            snrs.append(float("nan"))
            continue
        snr = float(sig.mean() / (noise.std() + 1e-8))
        snrs.append(snr)

    valid = [s for s in snrs if not (s != s)]  # filter nan
    return sum(valid) / len(valid) if valid else float("nan")


def cnr_3d(
    volume: torch.Tensor,
    roi1_mask: torch.Tensor,
    roi2_mask: torch.Tensor,
    background_mask: Optional[torch.Tensor] = None,
) -> float:
    """Contrast-to-Noise Ratio between two tissue regions.

    CNR = |mean(ROI1) - mean(ROI2)| / std(background)

    Parameters
    ----------
    roi1_mask, roi2_mask : Binary masks for two tissue classes.
    background_mask : Noise reference region (background).
    """
    if volume.dim() == 4:
        volume = volume.unsqueeze(0)
    B = volume.shape[0]
    cnrs = []
    for b in range(B):
        vol = volume[b, 0]
        mu1 = float(vol[roi1_mask[b, 0] > 0].mean())
        mu2 = float(vol[roi2_mask[b, 0] > 0].mean())
        if background_mask is not None:
            noise = float(vol[background_mask[b, 0] > 0].std())
        else:
            threshold = float(torch.quantile(vol.flatten(), 0.1))
            noise = float(vol[vol <= threshold].std())
        cnrs.append(abs(mu1 - mu2) / (noise + 1e-8))
    return sum(cnrs) / len(cnrs)
