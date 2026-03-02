"""CT dataset — supports LUNA16 (MetaImage) and LIDC-IDRI (DICOM)."""
from __future__ import annotations

from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

from ..loaders.nifti_loader import load_nifti
from ..loaders.dicom_loader import load_dicom_series
from .base_medical_dataset import BaseMedicalDataset


class CTDataset(BaseMedicalDataset):
    """CT 3-D patch super-resolution dataset.

    Parameters
    ----------
    root:
        Root directory.
    source:
        ``"nifti"`` | ``"dicom"``.
    hu_window:
        ``(center, width)`` HU window for windowing normalisation
        (e.g. ``(40, 80)`` for brain).  ``None`` uses percentile norm.
    **kwargs:
        Forwarded to :class:`BaseMedicalDataset`.
    """

    def __init__(
        self,
        root: str | Path,
        source: str = "nifti",
        hu_window: Optional[Tuple[float, float]] = None,
        split: str = "train",
        split_ratio: Tuple[float, float] = (0.8, 0.1),
        **kwargs,
    ) -> None:
        self.source = source.lower()
        self.hu_window = hu_window
        self._split_ratio = split_ratio
        super().__init__(root=root, split=split, **kwargs)

    def _load_files(self) -> None:
        all_files: List[Path] = []
        if self.source == "dicom":
            # Each sub-directory is one series
            all_files = [
                d for d in sorted(self.root.rglob("*"))
                if d.is_dir() and any(d.rglob("*.dcm"))
            ]
        else:
            all_files = sorted(self.root.rglob("*.nii.gz"))
            if not all_files:
                all_files = sorted(self.root.rglob("*.nii"))

        self._files = self._split_files(all_files)

    def _load_volume(self, path: Path) -> Tuple[np.ndarray, np.ndarray]:
        if self.source == "dicom" or path.is_dir():
            vol, spacing = load_dicom_series(path)
        else:
            vol, _, spacing = load_nifti(path)
        if self.hu_window is not None:
            center, width = self.hu_window
            lo, hi = center - width / 2, center + width / 2
            vol = np.clip(vol, lo, hi)
        return vol, spacing

    def _split_files(self, files: list) -> list:
        n = len(files)
        tr = int(n * self._split_ratio[0])
        va = int(n * self._split_ratio[1])
        if self.split == "train":
            return files[:tr]
        elif self.split == "val":
            return files[tr:tr + va]
        else:
            return files[tr + va:]
