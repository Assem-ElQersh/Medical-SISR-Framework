def __getattr__(name):
    """Lazy imports to avoid hard failures when optional deps are missing."""
    if name == "MRIDataset":
        from .datasets.mri_dataset import MRIDataset
        return MRIDataset
    if name == "CTDataset":
        from .datasets.ct_dataset import CTDataset
        return CTDataset
    if name == "PETDataset":
        from .datasets.pet_dataset import PETDataset
        return PETDataset
    if name == "MicroscopyDataset":
        from .datasets.microscopy_dataset import MicroscopyDataset
        return MicroscopyDataset
    if name == "OCTDataset":
        from .datasets.oct_dataset import OCTDataset
        return OCTDataset
    raise AttributeError(f"module 'data' has no attribute {name!r}")


__all__ = [
    "MRIDataset",
    "CTDataset",
    "PETDataset",
    "MicroscopyDataset",
    "OCTDataset",
]
