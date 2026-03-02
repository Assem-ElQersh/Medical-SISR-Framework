"""PET dataset — paired low-dose / high-dose NIfTI volumes."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch

from ..loaders.nifti_loader import load_nifti
from .base_medical_dataset import BaseMedicalDataset


class PETDataset(BaseMedicalDataset):
    """Paired low-dose → high-dose PET super-resolution dataset.

    Expected directory layout::

        root/
          subject_001/
            low_dose.nii.gz
            high_dose.nii.gz
          subject_002/
            ...

    The LR volume is the low-dose scan; HR is the high-dose scan.
    No synthetic downsampling is applied — the paired scans provide the
    real degradation.

    Parameters
    ----------
    lr_suffix / hr_suffix:
        Filename substrings to distinguish LR from HR files.
    """

    def __init__(
        self,
        root: str | Path,
        lr_suffix: str = "low",
        hr_suffix: str = "high",
        split: str = "train",
        split_ratio: Tuple[float, float] = (0.8, 0.1),
        **kwargs,
    ) -> None:
        self.lr_suffix = lr_suffix
        self.hr_suffix = hr_suffix
        self._split_ratio = split_ratio
        self._paired: List[Tuple[Path, Path]] = []
        super().__init__(root=root, split=split, **kwargs)

    def _load_files(self) -> None:
        pairs: List[Tuple[Path, Path]] = []
        for subj in sorted(self.root.iterdir()):
            if not subj.is_dir():
                continue
            lr_files = list(subj.glob(f"*{self.lr_suffix}*.nii.gz"))
            hr_files = list(subj.glob(f"*{self.hr_suffix}*.nii.gz"))
            if lr_files and hr_files:
                pairs.append((lr_files[0], hr_files[0]))

        n = len(pairs)
        tr = int(n * self._split_ratio[0])
        va = int(n * self._split_ratio[1])
        if self.split == "train":
            selected = pairs[:tr]
        elif self.split == "val":
            selected = pairs[tr:tr + va]
        else:
            selected = pairs[tr + va:]

        # Store paths as a list of (lr_path, hr_path) tuples
        self._paired = selected
        # _files stores hr_path for the base class patch-building
        self._files = [p[1] for p in selected]
        self._lr_map = {p[1]: p[0] for p in selected}

    def _load_volume(self, path: Path) -> Tuple[np.ndarray, np.ndarray]:
        vol, _, spacing = load_nifti(path)
        return vol, spacing

    def __getitem__(self, idx: int) -> Dict:
        entry = self._patches[idx]
        hr_path = entry["path"]
        lr_path = self._lr_map[hr_path]

        hr_vol, spacing = self._load_volume(hr_path)
        lr_vol, _ = self._load_volume(lr_path)

        if self.normalize_fn is not None:
            hr_vol = self.normalize_fn(hr_vol)
            lr_vol = self.normalize_fn(lr_vol)

        d0, h0, w0 = entry["coords"]
        p = self.patch_size
        hr_patch = hr_vol[d0:d0+p, h0:h0+p, w0:w0+p]
        lr_patch = lr_vol[d0:d0+p, h0:h0+p, w0:w0+p]

        hr_t = torch.from_numpy(hr_patch[np.newaxis]).float()
        lr_t = torch.from_numpy(lr_patch[np.newaxis]).float()

        sample = {"lr": lr_t, "hr": hr_t, "spacing": torch.tensor(spacing)}
        if self.transform is not None:
            sample = self.transform(sample)
        return sample
