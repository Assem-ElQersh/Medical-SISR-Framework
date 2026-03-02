"""Per-volume normalisation strategies for medical imaging."""
from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np


def zscore_normalize(
    volume: np.ndarray,
    mask: Optional[np.ndarray] = None,
    eps: float = 1e-8,
) -> np.ndarray:
    """Z-score normalisation: ``(x − μ) / σ`` computed per volume.

    This is the standard for MRI where absolute intensity has no physical
    meaning — only relative contrast matters.

    Parameters
    ----------
    volume:
        Input array (any shape).
    mask:
        Optional binary mask; statistics are computed only within mask.
    eps:
        Numerical stability term.
    """
    if mask is not None and mask.any():
        vals = volume[mask > 0]
    else:
        vals = volume
    mu = float(vals.mean())
    sigma = float(vals.std()) + eps
    return ((volume - mu) / sigma).astype(np.float32)


def percentile_normalize(
    volume: np.ndarray,
    plo: float = 1.0,
    phi: float = 99.0,
    mask: Optional[np.ndarray] = None,
) -> np.ndarray:
    """Percentile clipping + [0, 1] normalisation.

    Preferred for CT because the Hounsfield Unit scale is meaningful but
    outlier voxels (air, metal) would dominate simple min-max scaling.

    Parameters
    ----------
    volume:
        Input array.
    plo, phi:
        Lower / upper percentile thresholds.
    mask:
        Optional ROI mask for computing percentiles.
    """
    vals = volume[mask > 0] if (mask is not None and mask.any()) else volume
    lo = float(np.percentile(vals, plo))
    hi = float(np.percentile(vals, phi))
    vol = np.clip(volume, lo, hi)
    span = hi - lo
    if span < 1e-8:
        return np.zeros_like(vol)
    return ((vol - lo) / span).astype(np.float32)


def hu_window_normalize(
    volume: np.ndarray,
    center: float = 40.0,
    width: float = 80.0,
) -> np.ndarray:
    """Clinical HU window/level normalisation for CT.

    Clips to ``[center - width/2, center + width/2]`` and scales to [0, 1].

    Common windows:

    - Brain: center=40, width=80
    - Lung: center=-400, width=1500
    - Bone: center=700, width=3000
    - Abdomen: center=60, width=400
    """
    lo = center - width / 2.0
    hi = center + width / 2.0
    vol = np.clip(volume, lo, hi)
    return ((vol - lo) / (hi - lo)).astype(np.float32)


def minmax_normalize(volume: np.ndarray, eps: float = 1e-8) -> np.ndarray:
    """Simple [0, 1] min-max scaling."""
    lo, hi = float(volume.min()), float(volume.max())
    return ((volume - lo) / (hi - lo + eps)).astype(np.float32)


def build_normalizer(mode: str, **kwargs) -> Callable[[np.ndarray], np.ndarray]:
    """Factory that returns a zero-argument-normalise callable.

    Parameters
    ----------
    mode:
        ``"zscore"`` | ``"percentile"`` | ``"hu_window"`` | ``"minmax"``.
    **kwargs:
        Forwarded to the underlying normalisation function.
    """
    mode = mode.lower()
    if mode == "zscore":
        def fn(v): return zscore_normalize(v, **kwargs)
    elif mode == "percentile":
        def fn(v): return percentile_normalize(v, **kwargs)
    elif mode in ("hu_window", "hu"):
        def fn(v): return hu_window_normalize(v, **kwargs)
    elif mode == "minmax":
        def fn(v): return minmax_normalize(v, **kwargs)
    else:
        raise ValueError(f"Unknown normalisation mode: {mode}")
    return fn
