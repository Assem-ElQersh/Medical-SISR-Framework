"""DICOM series loader with basic anonymisation."""
from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

try:
    import pydicom
    from pydicom.sequence import Sequence as DicomSequence
except ImportError as exc:
    raise ImportError("pydicom is required: pip install pydicom") from exc


# Tags to blank out when anonymising
_ANON_TAGS = [
    "PatientName",
    "PatientID",
    "PatientBirthDate",
    "PatientSex",
    "PatientAge",
    "PatientAddress",
    "InstitutionName",
    "InstitutionAddress",
    "ReferringPhysicianName",
    "StudyDate",
    "SeriesDate",
    "AcquisitionDate",
    "ContentDate",
    "StudyTime",
    "SeriesTime",
    "AccessionNumber",
]


def load_dicom_series(
    directory: str | Path,
    dtype: type = np.float32,
) -> Tuple[np.ndarray, np.ndarray]:
    """Load a DICOM series from a directory.

    Slices are sorted by ``InstanceNumber`` (or ``SliceLocation``
    as fallback) and stacked along axis-0 (depth).

    Returns
    -------
    volume : np.ndarray
        Shape ``(D, H, W)``.
    voxel_spacing : np.ndarray
        ``[slice_thickness_mm, row_spacing_mm, col_spacing_mm]``.
    """
    files = _collect_dicom_files(Path(directory))
    if not files:
        raise FileNotFoundError(f"No DICOM files found in {directory}")

    slices = [pydicom.dcmread(str(f)) for f in files]
    slices = _sort_slices(slices)

    volume = np.stack(
        [s.pixel_array.astype(dtype) * float(getattr(s, "RescaleSlope", 1.0))
         + float(getattr(s, "RescaleIntercept", 0.0))
         for s in slices],
        axis=0,
    )

    spacing = _extract_spacing(slices)
    return volume, spacing


def anonymize_dicom(
    src_dir: str | Path,
    dst_dir: str | Path,
    patient_id: str = "ANON",
) -> None:
    """Copy a DICOM series to ``dst_dir`` with identifying tags stripped."""
    src = Path(src_dir)
    dst = Path(dst_dir)
    dst.mkdir(parents=True, exist_ok=True)

    for fp in _collect_dicom_files(src):
        ds = pydicom.dcmread(str(fp))
        for tag in _ANON_TAGS:
            if hasattr(ds, tag):
                setattr(ds, tag, "")
        ds.PatientID = patient_id
        rel = fp.relative_to(src)
        out = dst / rel
        out.parent.mkdir(parents=True, exist_ok=True)
        ds.save_as(str(out))


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _collect_dicom_files(directory: Path) -> List[Path]:
    files = []
    for root, _, fnames in os.walk(directory):
        for fn in fnames:
            fp = Path(root) / fn
            try:
                pydicom.dcmread(str(fp), stop_before_pixels=True)
                files.append(fp)
            except Exception:
                pass
    return files


def _sort_slices(slices: list) -> list:
    def _key(s):
        if hasattr(s, "InstanceNumber"):
            return int(s.InstanceNumber)
        if hasattr(s, "SliceLocation"):
            return float(s.SliceLocation)
        return 0

    return sorted(slices, key=_key)


def _extract_spacing(slices: list) -> np.ndarray:
    s0 = slices[0]
    row_sp = col_sp = 1.0
    if hasattr(s0, "PixelSpacing"):
        row_sp, col_sp = float(s0.PixelSpacing[0]), float(s0.PixelSpacing[1])
    thickness = 1.0
    if len(slices) > 1 and hasattr(slices[0], "ImagePositionPatient"):
        p0 = np.array([float(v) for v in slices[0].ImagePositionPatient])
        p1 = np.array([float(v) for v in slices[1].ImagePositionPatient])
        thickness = float(np.linalg.norm(p1 - p0))
    elif hasattr(s0, "SliceThickness"):
        thickness = float(s0.SliceThickness)
    return np.array([thickness, row_sp, col_sp], dtype=np.float32)
