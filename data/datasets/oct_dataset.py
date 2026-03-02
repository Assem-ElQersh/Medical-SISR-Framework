"""Retinal OCT dataset — axial resolution enhancement."""
from __future__ import annotations

from pathlib import Path
from typing import List, Tuple

import numpy as np

from ..loaders.dicom_loader import load_dicom_series
from ..loaders.nifti_loader import load_nifti
from .base_medical_dataset import BaseMedicalDataset


class OCTDataset(BaseMedicalDataset):
    """Retinal OCT 3-D patch dataset for axial resolution enhancement.

    OCT volumes have coarser resolution along the axial (A-scan) direction.
    The scale tuple ``(sd, 1, 1)`` captures z-only SR.

    Parameters
    ----------
    root:
        Root directory containing OCT volumes.
    source:
        ``"nifti"`` | ``"dicom"``.
    **kwargs:
        Forwarded to :class:`BaseMedicalDataset`.
    """

    def __init__(
        self,
        root: str | Path,
        source: str = "nifti",
        split: str = "train",
        split_ratio: Tuple[float, float] = (0.8, 0.1),
        **kwargs,
    ) -> None:
        self.source = source.lower()
        self._split_ratio = split_ratio
        super().__init__(root=root, split=split, **kwargs)

    def _load_files(self) -> None:
        all_files: List[Path] = []
        if self.source == "dicom":
            all_files = [
                d for d in sorted(self.root.rglob("*"))
                if d.is_dir() and any(d.rglob("*.dcm"))
            ]
        else:
            all_files = sorted(self.root.rglob("*.nii.gz"))
            if not all_files:
                all_files = sorted(self.root.rglob("*.nii"))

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
        if self.source == "dicom" or path.is_dir():
            vol, spacing = load_dicom_series(path)
        else:
            vol, _, spacing = load_nifti(path)
        return vol, spacing
