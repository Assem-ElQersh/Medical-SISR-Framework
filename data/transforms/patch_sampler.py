"""Foreground-weighted 3-D patch sampler."""
from __future__ import annotations

from typing import List, Optional, Tuple

import numpy as np
import torch


class ForegroundPatchSampler:
    """Sample 3-D patches with probability proportional to foreground content.

    Medical volumes are mostly background.  Uniform random sampling would
    waste compute on uninformative patches.  This sampler builds a
    foreground probability map from intensity and samples accordingly.

    Parameters
    ----------
    patch_size:
        Cubic edge length of each patch (voxels).
    threshold:
        Intensity percentile below which a voxel is considered background.
    oversample_fg:
        If ``True``, 50 % of patches are forced to contain foreground.
    seed:
        Random seed.
    """

    def __init__(
        self,
        patch_size: int = 32,
        threshold: float = 10.0,
        oversample_fg: bool = True,
        seed: Optional[int] = None,
    ) -> None:
        self.patch_size = patch_size
        self.threshold = threshold
        self.oversample_fg = oversample_fg
        self.rng = np.random.default_rng(seed)

    def sample(
        self,
        volume: np.ndarray,
        n_patches: int = 16,
    ) -> List[Tuple[int, int, int]]:
        """Return a list of ``(d0, h0, w0)`` patch corner coordinates.

        Parameters
        ----------
        volume:
            ``(D, H, W)`` numpy array.
        n_patches:
            Number of patches to sample.

        Returns
        -------
        list of ``(d0, h0, w0)`` tuples.
        """
        D, H, W = volume.shape
        p = self.patch_size
        if D < p or H < p or W < p:
            raise ValueError(
                f"Volume ({D},{H},{W}) too small for patch size {p}"
            )

        max_d, max_h, max_w = D - p, H - p, W - p
        fg_threshold = float(np.percentile(volume, self.threshold))

        coords = []
        attempts = 0
        max_attempts = n_patches * 50

        while len(coords) < n_patches and attempts < max_attempts:
            attempts += 1
            d0 = int(self.rng.integers(0, max_d + 1))
            h0 = int(self.rng.integers(0, max_h + 1))
            w0 = int(self.rng.integers(0, max_w + 1))
            patch = volume[d0:d0+p, h0:h0+p, w0:w0+p]

            if self.oversample_fg and len(coords) < n_patches // 2:
                if patch.mean() > fg_threshold:
                    coords.append((d0, h0, w0))
            else:
                coords.append((d0, h0, w0))

        if len(coords) < n_patches:
            # Fall back to random if not enough foreground patches found
            while len(coords) < n_patches:
                d0 = int(self.rng.integers(0, max_d + 1))
                h0 = int(self.rng.integers(0, max_h + 1))
                w0 = int(self.rng.integers(0, max_w + 1))
                coords.append((d0, h0, w0))

        return coords

    def extract(
        self,
        volume: np.ndarray,
        coords: Tuple[int, int, int],
    ) -> np.ndarray:
        """Extract a single patch from ``volume`` at corner ``coords``."""
        d0, h0, w0 = coords
        p = self.patch_size
        return volume[d0:d0+p, h0:h0+p, w0:w0+p].copy()
