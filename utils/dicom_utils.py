"""DICOM tag handling and anonymisation utilities."""
from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, List, Optional

try:
    import pydicom
except ImportError as exc:
    raise ImportError("pydicom is required: pip install pydicom") from exc


def read_dicom_tags(path: str, tags: Optional[List[str]] = None) -> Dict[str, Any]:
    """Read DICOM tags from a file.

    Parameters
    ----------
    path : Path to a ``.dcm`` file.
    tags : List of tag names to extract.  If ``None``, returns all tags.

    Returns
    -------
    Dict mapping tag name → value.
    """
    ds = pydicom.dcmread(str(path), stop_before_pixels=True)
    if tags is None:
        return {
            elem.keyword: elem.value
            for elem in ds
            if elem.keyword
        }
    return {
        tag: getattr(ds, tag, None)
        for tag in tags
    }


def write_dicom_tags(
    path: str,
    tags: Dict[str, Any],
    output_path: Optional[str] = None,
) -> None:
    """Write DICOM tags to a file.

    Parameters
    ----------
    path : Input ``.dcm`` file.
    tags : Dict of tag name → new value.
    output_path : Where to save modified DICOM (overwrites if ``None``).
    """
    ds = pydicom.dcmread(str(path))
    for tag, value in tags.items():
        if hasattr(ds, tag):
            setattr(ds, tag, value)
    save_to = output_path or path
    ds.save_as(str(save_to))


def update_spacing_tags(
    path: str,
    voxel_spacing: tuple,
    output_path: Optional[str] = None,
) -> None:
    """Update DICOM voxel spacing tags after SR.

    Parameters
    ----------
    path : Input ``.dcm`` file.
    voxel_spacing : ``(slice_thickness, row_spacing, col_spacing)`` in mm.
    output_path : Where to save.
    """
    ds = pydicom.dcmread(str(path))
    ds.SliceThickness = str(voxel_spacing[0])
    ds.PixelSpacing = [str(voxel_spacing[1]), str(voxel_spacing[2])]
    save_to = output_path or path
    ds.save_as(str(save_to))
