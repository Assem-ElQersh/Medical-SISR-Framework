from .registry import build_model, register_model, list_models
from .base_model_3d import Base3DSRModel

from . import cnn3d
from . import transformer3d
from . import physics_informed
from . import diffusion
from . import uncertainty
from . import lightweight3d
from . import gan
from . import meta_sr

__all__ = ["build_model", "register_model", "list_models", "Base3DSRModel"]
