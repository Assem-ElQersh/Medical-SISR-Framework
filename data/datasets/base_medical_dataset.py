"""Abstract base class for all 3-D medical SR datasets."""
from __future__ import annotations

import abc
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset


class BaseMedicalDataset(Dataset, abc.ABC):
    """Abstract 3-D patch-based medical SR dataset.

    Sub-classes must implement :meth:`_load_files` (populate
    ``self._files``) and :meth:`_load_volume` (load one case as a
    ``(D, H, W)`` numpy array).

    The base class handles:

    - Foreground-weighted 3-D patch extraction
    - On-the-fly HR↔LR simulation via a ``degradation_fn``
    - Optional augmentation and normalisation callbacks

    Parameters
    ----------
    root:
        Dataset root directory.
    patch_size:
        Cubic patch edge length (voxels).
    scale:
        Anisotropic upsampling factors ``(sd, sh, sw)`` — the LR patch is
        obtained by downsampling the HR patch by these factors.
    split:
        ``"train"`` | ``"val"`` | ``"test"``.
    transform:
        Callable applied to ``(lr, hr)`` pair before returning.
    degradation_fn:
        Physics-based LR simulation.  If ``None``, simple trilinear
        downsampling is used.
    normalize_fn:
        Volume-level normalisation applied before patching.
    foreground_threshold:
        Minimum mean intensity for a patch to be accepted as foreground.
    patches_per_volume:
        Number of patches to sample per volume per epoch.
    """

    def __init__(
        self,
        root: str | Path,
        patch_size: int = 32,
        scale: Tuple[int, int, int] = (4, 1, 1),
        split: str = "train",
        transform: Optional[Callable] = None,
        degradation_fn: Optional[Callable] = None,
        normalize_fn: Optional[Callable] = None,
        foreground_threshold: float = 0.1,
        patches_per_volume: int = 32,
    ) -> None:
        super().__init__()
        self.root = Path(root)
        self.patch_size = patch_size
        self.scale = scale
        self.split = split
        self.transform = transform
        self.degradation_fn = degradation_fn
        self.normalize_fn = normalize_fn
        self.foreground_threshold = foreground_threshold
        self.patches_per_volume = patches_per_volume

        self._files: List[Path] = []
        self._patches: List[Dict[str, Any]] = []
        self._load_files()
        self._build_patch_index()

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def _load_files(self) -> None:
        """Populate ``self._files`` with paths to all usable volumes."""

    @abc.abstractmethod
    def _load_volume(self, path: Path) -> Tuple[np.ndarray, np.ndarray]:
        """Load one case.

        Returns
        -------
        volume : np.ndarray
            ``(D, H, W)`` float32 array.
        voxel_spacing : np.ndarray
            ``(3,)`` mm spacing ``[dz, dy, dx]``.
        """

    # ------------------------------------------------------------------
    # Dataset interface
    # ------------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._patches)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        entry = self._patches[idx]
        vol, spacing = self._load_volume(entry["path"])

        if self.normalize_fn is not None:
            vol = self.normalize_fn(vol)

        hr = self._extract_patch(vol, entry["coords"])  # (D,H,W)

        if self.degradation_fn is not None:
            lr = self.degradation_fn(hr, self.scale)
        else:
            lr = self._simple_downsample(hr, self.scale)

        hr_t = torch.from_numpy(hr[np.newaxis]).float()  # (1,D,H,W)
        lr_t = torch.from_numpy(lr[np.newaxis]).float()

        sample = {"lr": lr_t, "hr": hr_t, "spacing": torch.tensor(spacing)}

        if self.transform is not None:
            sample = self.transform(sample)

        return sample

    # ------------------------------------------------------------------
    # Patch index
    # ------------------------------------------------------------------

    def _build_patch_index(self) -> None:
        """Pre-compute (file, corner) entries for all patches."""
        rng = np.random.default_rng(42)
        for fpath in self._files:
            try:
                vol, _ = self._load_volume(fpath)
            except Exception:
                continue
            D, H, W = vol.shape
            p = self.patch_size
            if D < p or H < p or W < p:
                continue
            for _ in range(self.patches_per_volume):
                for _attempt in range(20):
                    d0 = int(rng.integers(0, D - p + 1))
                    h0 = int(rng.integers(0, H - p + 1))
                    w0 = int(rng.integers(0, W - p + 1))
                    patch = vol[d0:d0+p, h0:h0+p, w0:w0+p]
                    if patch.mean() >= self.foreground_threshold:
                        self._patches.append({
                            "path": fpath,
                            "coords": (d0, h0, w0),
                        })
                        break

    def _extract_patch(
        self, vol: np.ndarray, coords: Tuple[int, int, int]
    ) -> np.ndarray:
        d0, h0, w0 = coords
        p = self.patch_size
        return vol[d0:d0+p, h0:h0+p, w0:w0+p].copy()

    @staticmethod
    def _simple_downsample(
        hr: np.ndarray, scale: Tuple[int, int, int]
    ) -> np.ndarray:
        """Trilinear downsampling via torch interpolate."""
        sd, sh, sw = scale
        t = torch.from_numpy(hr[np.newaxis, np.newaxis]).float()
        D, H, W = hr.shape
        lr = torch.nn.functional.interpolate(
            t,
            size=(max(1, D // sd), max(1, H // sh), max(1, W // sw)),
            mode="trilinear",
            align_corners=False,
        )
        return lr.squeeze().numpy()
