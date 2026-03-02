"""TIFF z-stack loader for fluorescence microscopy data."""
from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple, Union

import numpy as np

try:
    import tifffile
except ImportError as exc:
    raise ImportError("tifffile is required: pip install tifffile") from exc


def load_tiff_stack(
    path: str | Path,
    dtype: type = np.float32,
    axes: Optional[str] = None,
) -> Tuple[np.ndarray, Optional[float]]:
    """Load a TIFF z-stack into a ``(D, H, W)`` numpy array.

    Parameters
    ----------
    path:
        Path to a multi-page TIFF file **or** a directory containing
        single-page TIFFs named in sort order.
    dtype:
        Output array dtype.
    axes:
        Explicit axes string (e.g. ``"ZYX"``). If ``None``, inferred
        from the file's OME-XML metadata when available.

    Returns
    -------
    volume : np.ndarray
        Shape ``(D, H, W)`` or ``(D, H, W, C)`` for multi-channel.
    voxel_z_um : float | None
        Z-voxel size in micrometres (from OME metadata), or None.
    """
    path = Path(path)
    if path.is_dir():
        return _load_from_directory(path, dtype)

    with tifffile.TiffFile(str(path)) as tif:
        volume = tif.asarray().astype(dtype)
        voxel_z = _extract_z_spacing(tif)

    volume = _ensure_dhw(volume, axes, tif_axes=_get_tif_axes(path))
    return volume, voxel_z


def save_tiff_stack(
    volume: np.ndarray,
    path: str | Path,
    voxel_z_um: Optional[float] = None,
    voxel_xy_um: float = 1.0,
) -> None:
    """Save ``(D, H, W)`` volume as a multi-page TIFF.

    Embeds basic OME-XML metadata with voxel spacing when ``voxel_z_um``
    is provided.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    if voxel_z_um is not None:
        metadata = {
            "axes": "ZYX",
            "PhysicalSizeZ": voxel_z_um,
            "PhysicalSizeZUnit": "µm",
            "PhysicalSizeY": voxel_xy_um,
            "PhysicalSizeX": voxel_xy_um,
        }
        tifffile.imwrite(
            str(path), volume.astype(np.float32), metadata=metadata, imagej=True
        )
    else:
        tifffile.imwrite(str(path), volume.astype(np.float32))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _load_from_directory(
    directory: Path, dtype: type
) -> Tuple[np.ndarray, None]:
    files = sorted(
        f for f in directory.iterdir()
        if f.suffix.lower() in {".tif", ".tiff"}
    )
    if not files:
        raise FileNotFoundError(f"No TIFF files in {directory}")
    slices = [tifffile.imread(str(f)).astype(dtype) for f in files]
    return np.stack(slices, axis=0), None


def _extract_z_spacing(tif: "tifffile.TiffFile") -> Optional[float]:
    try:
        for page in tif.pages:
            tags = page.tags
            if "XResolution" in tags:
                pass
        # OME-XML path
        if tif.ome_metadata:
            import xml.etree.ElementTree as ET
            root = ET.fromstring(tif.ome_metadata)
            ns = {"ome": root.tag.split("}")[0].lstrip("{")}
            px = root.find(".//ome:Pixels", ns)
            if px is not None and "PhysicalSizeZ" in px.attrib:
                return float(px.attrib["PhysicalSizeZ"])
        # ImageJ metadata path
        if tif.imagej_metadata and "spacing" in tif.imagej_metadata:
            return float(tif.imagej_metadata["spacing"])
    except Exception:
        pass
    return None


def _get_tif_axes(path: Path) -> str:
    try:
        with tifffile.TiffFile(str(path)) as tif:
            if hasattr(tif, "series") and tif.series:
                return tif.series[0].axes
    except Exception:
        pass
    return ""


def _ensure_dhw(
    volume: np.ndarray, axes: Optional[str], tif_axes: str
) -> np.ndarray:
    ax = (axes or tif_axes or "").upper()
    if "Z" in ax and "Y" in ax and "X" in ax:
        order = [ax.index("Z"), ax.index("Y"), ax.index("X")]
        if volume.ndim >= 3:
            extra = list(range(len(order), volume.ndim))
            volume = volume.transpose(order + extra)
    # Ensure at least 3-D (D, H, W)
    while volume.ndim < 3:
        volume = volume[np.newaxis]
    return volume
