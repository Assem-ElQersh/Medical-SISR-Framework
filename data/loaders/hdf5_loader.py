"""HDF5 loader for the fastMRI dataset format."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np

try:
    import h5py
except ImportError as exc:
    raise ImportError("h5py is required: pip install h5py") from exc


class FastMRILoader:
    """Read fastMRI HDF5 files (.h5).

    fastMRI files contain::

        /kspace        — complex k-space  (num_coils, num_slices, H, W)
        /reconstruction_rss  — root-sum-of-squares recon (num_slices, H, W)
        /reconstruction_esc  — ESC recon (optional)
        /attrs         — acquisition metadata

    Parameters
    ----------
    path:
        Path to the ``.h5`` file.
    target_key:
        Which reconstruction to use as the ground-truth HR volume.
    """

    def __init__(
        self,
        path: str | Path,
        target_key: str = "reconstruction_rss",
    ) -> None:
        self.path = Path(path)
        self.target_key = target_key

    def load_volume(self) -> Tuple[np.ndarray, Dict]:
        """Return ``(volume, attrs)`` where volume is ``(D, H, W)``."""
        with h5py.File(self.path, "r") as f:
            if self.target_key in f:
                vol = f[self.target_key][:]          # (slices, H, W)
            else:
                vol = self._rss_from_kspace(f)
            attrs = dict(f.attrs)
        return vol.astype(np.float32), attrs

    def load_kspace(self) -> Tuple[np.ndarray, Dict]:
        """Return raw k-space ``(coils, slices, H, W)`` complex64."""
        with h5py.File(self.path, "r") as f:
            kspace = f["kspace"][:]
            attrs = dict(f.attrs)
        return kspace.astype(np.complex64), attrs

    @staticmethod
    def _rss_from_kspace(f: h5py.File) -> np.ndarray:
        kspace = f["kspace"][:]                  # (coils, slices, H, W)
        image = np.fft.ifftshift(
            np.fft.ifft2(np.fft.ifftshift(kspace, axes=(-2, -1)), axes=(-2, -1)),
            axes=(-2, -1),
        )
        rss = np.sqrt(np.sum(np.abs(image) ** 2, axis=0))  # (slices, H, W)
        return rss.astype(np.float32)

    @classmethod
    def list_files(cls, directory: str | Path, suffix: str = ".h5") -> List[Path]:
        """Recursively list all HDF5 files under ``directory``."""
        return sorted(Path(directory).rglob(f"*{suffix}"))
