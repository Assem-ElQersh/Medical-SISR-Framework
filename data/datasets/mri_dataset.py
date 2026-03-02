"""MRI dataset — supports IXI, HCP, fastMRI, BraTS."""
from __future__ import annotations

from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ..loaders.nifti_loader import load_nifti
from ..loaders.hdf5_loader import FastMRILoader
from .base_medical_dataset import BaseMedicalDataset


class MRIDataset(BaseMedicalDataset):
    """MRI 3-D patch super-resolution dataset.

    Supported dataset layouts:

    - **IXI / HCP / BraTS**: directories containing ``*.nii.gz`` files.
    - **fastMRI**: directories containing ``*.h5`` files.

    Parameters
    ----------
    root:
        Root directory of the dataset.
    modality:
        Image sub-type — ``"T1"``, ``"T2"``, ``"FLAIR"``, ``"DWI"``, etc.
        Used for file filtering in BraTS-style datasets.
    source:
        ``"nifti"`` | ``"fastmri"`` — controls which loader is used.
    split_ratio:
        ``(train, val)`` fractions; remainder goes to test.
    **kwargs:
        Forwarded to :class:`BaseMedicalDataset`.
    """

    def __init__(
        self,
        root: str | Path,
        modality: str = "T1",
        source: str = "nifti",
        split: str = "train",
        split_ratio: Tuple[float, float] = (0.8, 0.1),
        **kwargs,
    ) -> None:
        self.modality = modality.upper()
        self.source = source.lower()
        self._split_ratio = split_ratio
        super().__init__(root=root, split=split, **kwargs)

    # ------------------------------------------------------------------
    def _load_files(self) -> None:
        all_files: List[Path] = []
        if self.source == "fastmri":
            all_files = FastMRILoader.list_files(self.root, suffix=".h5")
        else:
            # NIfTI — accept files containing the modality string or generic
            patterns = [f"*{self.modality}*.nii.gz", "*.nii.gz", "*.nii"]
            seen = set()
            for pat in patterns:
                for fp in sorted(self.root.rglob(pat)):
                    if fp not in seen:
                        all_files.append(fp)
                        seen.add(fp)
                if all_files:
                    break

        self._files = self._split_files(all_files)

    def _load_volume(self, path: Path) -> Tuple[np.ndarray, np.ndarray]:
        if self.source == "fastmri" or path.suffix == ".h5":
            loader = FastMRILoader(path)
            vol, _ = loader.load_volume()
            spacing = np.array([1.0, 1.0, 1.0], dtype=np.float32)
        else:
            vol, _, spacing = load_nifti(path)
        return vol, spacing

    # ------------------------------------------------------------------
    def _split_files(self, files: List[Path]) -> List[Path]:
        n = len(files)
        tr = int(n * self._split_ratio[0])
        va = int(n * self._split_ratio[1])
        if self.split == "train":
            return files[:tr]
        elif self.split == "val":
            return files[tr:tr + va]
        else:
            return files[tr + va:]
