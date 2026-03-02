"""Clinical downstream metrics for 3-D medical SR evaluation.

Beyond PSNR/SSIM, clinical validation requires metrics that directly
reflect diagnostic utility:

- Dice score after thresholded segmentation
- Radiomics feature stability (first-order statistics)
- Lesion size error (connected-component analysis)
- Edge sharpness within an ROI
- Structural consistency index (SCI)

All functions accept ``(B, C, D, H, W)`` tensors.
"""
from __future__ import annotations

from typing import Dict, List, Optional

import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _otsu_threshold(vol: torch.Tensor) -> float:
    """Compute Otsu threshold from the flattened volume histogram."""
    flat = vol.flatten()
    n_bins = 256
    mn, mx = float(flat.min()), float(flat.max())
    if mx <= mn:
        return float(mn)
    bins = torch.linspace(mn, mx, n_bins + 1, device=vol.device)
    hist = torch.histc(flat, bins=n_bins, min=mn, max=mx)
    hist = hist / hist.sum()

    best_var, best_t = -1.0, mn
    for k in range(1, n_bins):
        w0 = hist[:k].sum()
        w1 = hist[k:].sum()
        if w0 == 0 or w1 == 0:
            continue
        mu0 = (bins[:k] * hist[:k]).sum() / w0
        mu1 = (bins[k:] * hist[k:]).sum() / w1
        var_b = float(w0 * w1 * (mu0 - mu1) ** 2)
        if var_b > best_var:
            best_var = var_b
            best_t = float(bins[k])
    return best_t


# ---------------------------------------------------------------------------
# 1. Dice after segmentation
# ---------------------------------------------------------------------------

def dice_after_segmentation(
    sr: torch.Tensor,
    hr: torch.Tensor,
    threshold: Optional[float] = None,
    smooth: float = 1e-6,
) -> float:
    """3-D Dice coefficient after Otsu thresholding.

    Both SR and HR are binarised with the same threshold (computed on HR).
    A Dice close to 1.0 indicates the SR preserves anatomical boundaries.

    Parameters
    ----------
    sr, hr : ``(B, C, D, H, W)``
    threshold : fixed threshold (uses Otsu on HR if None)
    smooth : Laplace smoothing to avoid div-by-zero

    Returns
    -------
    float — mean Dice over the batch.
    """
    if threshold is None:
        threshold = _otsu_threshold(hr)

    sr_bin = (sr > threshold).float()
    hr_bin = (hr > threshold).float()

    intersection = (sr_bin * hr_bin).sum(dim=(-3, -2, -1))
    denom = sr_bin.sum(dim=(-3, -2, -1)) + hr_bin.sum(dim=(-3, -2, -1))
    dice = (2 * intersection + smooth) / (denom + smooth)
    return float(dice.mean())


# ---------------------------------------------------------------------------
# 2. Radiomics feature stability
# ---------------------------------------------------------------------------

def radiomics_stability(
    sr: torch.Tensor,
    hr: torch.Tensor,
) -> Dict[str, float]:
    """First-order radiomics feature stability.

    Computes mean, std, energy, entropy, and kurtosis for both SR and HR,
    then returns the relative percentage deviation of each feature.

    Parameters
    ----------
    sr, hr : ``(B, C, D, H, W)``

    Returns
    -------
    dict mapping feature name → mean relative % deviation across batch.
    """
    def _features(vol: torch.Tensor) -> Dict[str, torch.Tensor]:
        flat = vol.flatten(start_dim=2)  # (B, C, N)
        mn = flat.mean(dim=-1)
        sd = flat.std(dim=-1)
        energy = (flat ** 2).sum(dim=-1)
        # Entropy via histogram approximation
        p = torch.softmax(flat / (flat.std(dim=-1, keepdim=True).clamp(min=1e-8)), dim=-1)
        entropy = -(p * (p.clamp(min=1e-8).log())).sum(dim=-1)
        # Kurtosis
        diff = flat - mn.unsqueeze(-1)
        kurt = ((diff ** 4).mean(dim=-1)) / ((diff ** 2).mean(dim=-1).clamp(min=1e-8) ** 2)
        return {"mean": mn, "std": sd, "energy": energy, "entropy": entropy, "kurtosis": kurt}

    f_sr = _features(sr)
    f_hr = _features(hr)

    result = {}
    for k in f_sr:
        diff = (f_sr[k] - f_hr[k]).abs()
        rel_dev = diff / (f_hr[k].abs().clamp(min=1e-8)) * 100.0
        result[k] = float(rel_dev.mean())
    return result


# ---------------------------------------------------------------------------
# 3. Lesion size error
# ---------------------------------------------------------------------------

def lesion_size_error(
    sr: torch.Tensor,
    hr: torch.Tensor,
    threshold: Optional[float] = None,
) -> float:
    """Relative lesion volume error based on connected-component analysis.

    Uses scipy for connected-component labelling (CPU, per-batch item).

    Parameters
    ----------
    sr, hr : ``(B, 1, D, H, W)`` — single-channel volumes.
    threshold : binarisation threshold (Otsu on HR if None).

    Returns
    -------
    float — mean relative lesion size error (%) over batch.
    """
    try:
        from scipy.ndimage import label as cc_label
        import numpy as np
    except ImportError:
        return float("nan")

    if threshold is None:
        threshold = _otsu_threshold(hr)

    sr_np = (sr[:, 0] > threshold).cpu().numpy()  # (B, D, H, W)
    hr_np = (hr[:, 0] > threshold).cpu().numpy()

    errors = []
    for b in range(sr_np.shape[0]):
        _, n_sr = cc_label(sr_np[b])
        _, n_hr = cc_label(hr_np[b])
        # Count voxels as proxy for volume
        vol_sr = float(sr_np[b].sum())
        vol_hr = float(hr_np[b].sum())
        if vol_hr > 0:
            errors.append(abs(vol_sr - vol_hr) / vol_hr * 100.0)
        else:
            errors.append(0.0)

    return float(sum(errors) / max(1, len(errors)))


# ---------------------------------------------------------------------------
# 4. ROI edge sharpness
# ---------------------------------------------------------------------------

def roi_edge_sharpness(
    vol: torch.Tensor,
    roi_mask: Optional[torch.Tensor] = None,
) -> float:
    """Mean gradient magnitude within an ROI.

    Higher values indicate sharper edges (better structural detail).

    Parameters
    ----------
    vol : ``(B, C, D, H, W)``
    roi_mask : optional ``(B, 1, D, H, W)`` binary mask.  If None,
        computes over the full volume.

    Returns
    -------
    float — mean gradient magnitude.
    """
    gd = (vol[:, :, 1:, :, :] - vol[:, :, :-1, :, :]).abs()
    gh = (vol[:, :, :, 1:, :] - vol[:, :, :, :-1, :]).abs()
    gw = (vol[:, :, :, :, 1:] - vol[:, :, :, :, :-1]).abs()

    min_d = min(gd.shape[2], gh.shape[2], gw.shape[2])
    min_h = min(gd.shape[3], gh.shape[3], gw.shape[3])
    min_w = min(gd.shape[4], gh.shape[4], gw.shape[4])

    grad_mag = (
        gd[:, :, :min_d, :min_h, :min_w] +
        gh[:, :, :min_d, :min_h, :min_w] +
        gw[:, :, :min_d, :min_h, :min_w]
    )

    if roi_mask is not None:
        mask_crop = roi_mask[:, :, :min_d, :min_h, :min_w].float()
        if mask_crop.sum() > 0:
            return float((grad_mag * mask_crop).sum() / mask_crop.sum())

    return float(grad_mag.mean())


# ---------------------------------------------------------------------------
# 5. Structural Consistency Index (SCI)
# ---------------------------------------------------------------------------

def structural_consistency_index(
    sr: torch.Tensor,
    hr: torch.Tensor,
    c1: float = 0.01,
    c2: float = 0.03,
) -> float:
    """Structural Consistency Index (SCI) — slice-averaged SSIM components.

    Computed per 2-D axial slice and averaged over D × B, separating
    luminance, contrast, and structure terms so each can be inspected.

    Parameters
    ----------
    sr, hr : ``(B, C, D, H, W)``

    Returns
    -------
    float — mean SCI in [0, 1].
    """
    B, C, D, H, W = sr.shape
    sr_s = sr.permute(0, 2, 1, 3, 4).reshape(B * D, C, H, W)
    hr_s = hr.permute(0, 2, 1, 3, 4).reshape(B * D, C, H, W)

    mu_sr = sr_s.mean(dim=(-2, -1), keepdim=True)
    mu_hr = hr_s.mean(dim=(-2, -1), keepdim=True)
    sigma_sr = sr_s.var(dim=(-2, -1), keepdim=True).sqrt()
    sigma_hr = hr_s.var(dim=(-2, -1), keepdim=True).sqrt()
    sigma_cross = ((sr_s - mu_sr) * (hr_s - mu_hr)).mean(dim=(-2, -1), keepdim=True)

    data_range = max(float(hr.max() - hr.min()), 1e-8)
    c1v = (c1 * data_range) ** 2
    c2v = (c2 * data_range) ** 2

    luminance = (2 * mu_sr * mu_hr + c1v) / (mu_sr ** 2 + mu_hr ** 2 + c1v)
    contrast = (2 * sigma_sr * sigma_hr + c2v) / (sigma_sr ** 2 + sigma_hr ** 2 + c2v)
    structure = (sigma_cross + c2v / 2) / (sigma_sr * sigma_hr + c2v / 2)

    sci = luminance * contrast * structure
    return float(sci.mean())


# ---------------------------------------------------------------------------
# ClinicalEvaluator
# ---------------------------------------------------------------------------

class ClinicalEvaluator:
    """Accumulates and summarises clinical downstream metrics.

    Mirrors the interface of :class:`metrics.evaluator.Evaluator`.

    Parameters
    ----------
    metrics : list of metric names to compute.
        Supported: ``"dice"``, ``"radiomics"``, ``"lesion_size"``,
        ``"roi_sharpness"``, ``"sci"``.
    """

    SUPPORTED = {"dice", "radiomics", "lesion_size", "roi_sharpness", "sci"}

    def __init__(
        self,
        metrics: List[str] = ("dice", "roi_sharpness", "sci"),
        threshold: Optional[float] = None,
    ) -> None:
        self.metrics = [m for m in metrics if m in self.SUPPORTED]
        self.threshold = threshold
        self._reset()

    def _reset(self) -> None:
        self._sums: Dict[str, float] = {m: 0.0 for m in self.metrics}
        self._counts: Dict[str, int] = {m: 0 for m in self.metrics}

    def update(
        self,
        sr: torch.Tensor,
        hr: torch.Tensor,
        roi_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, float]:
        """Compute metrics for one batch and accumulate."""
        results: Dict[str, float] = {}

        if "dice" in self.metrics:
            v = dice_after_segmentation(sr, hr, self.threshold)
            results["dice"] = v
            self._sums["dice"] += v
            self._counts["dice"] += 1

        if "radiomics" in self.metrics:
            rad = radiomics_stability(sr, hr)
            mean_dev = sum(rad.values()) / max(1, len(rad))
            results["radiomics_mean_deviation"] = mean_dev
            self._sums["radiomics"] += mean_dev
            self._counts["radiomics"] += 1

        if "lesion_size" in self.metrics:
            v = lesion_size_error(sr, hr, self.threshold)
            results["lesion_size_error"] = v
            self._sums["lesion_size"] += v
            self._counts["lesion_size"] += 1

        if "roi_sharpness" in self.metrics:
            v = roi_edge_sharpness(sr, roi_mask)
            results["roi_sharpness"] = v
            self._sums["roi_sharpness"] += v
            self._counts["roi_sharpness"] += 1

        if "sci" in self.metrics:
            v = structural_consistency_index(sr, hr)
            results["sci"] = v
            self._sums["sci"] += v
            self._counts["sci"] += 1

        return results

    def summary(self) -> Dict[str, float]:
        """Return averaged metrics over all accumulated batches."""
        return {
            m: self._sums[m] / max(1, self._counts[m])
            for m in self.metrics
        }

    def reset(self) -> None:
        self._reset()

    def __repr__(self) -> str:
        s = self.summary()
        parts = [f"{k}={v:.4f}" for k, v in s.items()]
        return "ClinicalEvaluator(" + ", ".join(parts) + ")"
