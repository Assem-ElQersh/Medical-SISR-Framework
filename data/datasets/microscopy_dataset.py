"""Fluorescence microscopy dataset — TIFF z-stacks."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ..loaders.tiff_loader import load_tiff_stack
from .base_medical_dataset import BaseMedicalDataset


class MicroscopyDataset(BaseMedicalDataset):
    """Fluorescence microscopy z-stack patch dataset.

    Designed for anisotropic → isotropic reconstruction (CARE-style)
    where the axial (z) resolution is much lower than lateral (xy).

    Parameters
    ----------
    root:
        Directory containing ``*.tif`` or ``*.tiff`` files.
    z_anisotropy:
        Ratio of z-voxel size to xy-voxel size.  Used to set the
        default scale when no degradation_fn is provided.
    **kwargs:
        Forwarded to :class:`BaseMedicalDataset`.
    """

    def __init__(
        self,
        root: str | Path,
        z_anisotropy: float = 3.0,
        split: str = "train",
        split_ratio: Tuple[float, float] = (0.8, 0.1),
        **kwargs,
    ) -> None:
        self.z_anisotropy = z_anisotropy
        self._split_ratio = split_ratio
        super().__init__(root=root, split=split, **kwargs)

    def _load_files(self) -> None:
        all_files: List[Path] = []
        for suffix in ("*.tif", "*.tiff"):
            all_files.extend(sorted(self.root.rglob(suffix)))
        all_files = list(dict.fromkeys(all_files))  # de-dup

        n = len(all_files)
        tr = int(n * self._split_ratio[0])
        va = int(n * self._split_ratio[1])
        if self.split == "train":
            self._files = all_files[:tr]
        elif self.split == "val":
            self._files = all_files[tr:tr + va]
        else:
            self._files = all_files[tr + va:]

    def _load_volume(self, path: Path) -> Tuple[np.ndarray, np.ndarray]:
        vol, voxel_z_um = load_tiff_stack(path)
        if voxel_z_um is not None:
            spacing = np.array([voxel_z_um, 1.0, 1.0], dtype=np.float32)
        else:
            spacing = np.array([self.z_anisotropy, 1.0, 1.0], dtype=np.float32)
        return vol.astype(np.float32), spacing
