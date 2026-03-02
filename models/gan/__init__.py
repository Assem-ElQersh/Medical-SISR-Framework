"""GAN-based 3-D medical SR models."""
from .discriminator3d import PatchDisc3D, FrequencyDisc3D
from .medical_gan_sr import MedicalGANSR
from .volumetric_gan_sr import VolumetricGANSR
from .hallucination_detector import detect_hallucinations, hallucination_score

__all__ = [
    "PatchDisc3D",
    "FrequencyDisc3D",
    "MedicalGANSR",
    "VolumetricGANSR",
    "detect_hallucinations",
    "hallucination_score",
]
