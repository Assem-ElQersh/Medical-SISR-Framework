"""3-D volume slice visualiser: axial, coronal, sagittal views."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import numpy as np

try:
    import matplotlib.pyplot as plt
    _MPL = True
except ImportError:
    _MPL = False


def plot_slices(
    volume: np.ndarray,
    title: str = "Volume",
    cmap: str = "gray",
    figsize: Tuple[int, int] = (15, 5),
    save_path: Optional[str] = None,
) -> None:
    """Show axial, coronal, sagittal centre slices of a 3-D volume.

    Parameters
    ----------
    volume : ``(D, H, W)`` numpy array.
    title : Figure title.
    cmap : Matplotlib colormap.
    save_path : If provided, save figure to this path.
    """
    if not _MPL:
        raise ImportError("matplotlib is required for visualisation.")

    D, H, W = volume.shape
    axial = volume[D // 2]
    coronal = volume[:, H // 2, :]
    sagittal = volume[:, :, W // 2]

    fig, axes = plt.subplots(1, 3, figsize=figsize)
    for ax, img, label in zip(
        axes,
        [axial, coronal, sagittal],
        ["Axial", "Coronal", "Sagittal"],
    ):
        ax.imshow(img, cmap=cmap, aspect="auto")
        ax.set_title(label)
        ax.axis("off")

    fig.suptitle(title, fontsize=14)
    plt.tight_layout()

    if save_path:
        Path(save_path).parent.mkdir(parents=True, exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
        plt.close()
    else:
        plt.show()


def save_slice_grid(
    lr: np.ndarray,
    sr: np.ndarray,
    hr: np.ndarray,
    save_path: str,
    cmap: str = "gray",
) -> None:
    """Save a comparison grid: LR | SR | HR for axial/coronal/sagittal.

    Parameters
    ----------
    lr, sr, hr : ``(D, H, W)`` volumes.
    save_path : Output image path.
    """
    if not _MPL:
        raise ImportError("matplotlib is required for visualisation.")

    def get_slices(vol):
        D, H, W = vol.shape
        return vol[D // 2], vol[:, H // 2, :], vol[:, :, W // 2]

    fig, axes = plt.subplots(3, 3, figsize=(15, 12))
    for row, (vol, label) in enumerate([(lr, "LR"), (sr, "SR"), (hr, "HR")]):
        for col, (img, view) in enumerate(
            zip(get_slices(vol), ["Axial", "Coronal", "Sagittal"])
        ):
            axes[row, col].imshow(img, cmap=cmap, aspect="auto")
            axes[row, col].set_title(f"{label} {view}")
            axes[row, col].axis("off")

    plt.tight_layout()
    Path(save_path).parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close()
