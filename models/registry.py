"""Model registry — @register_model decorator + build_model factory."""
from __future__ import annotations

from typing import Any, Callable, Dict, Optional, Type

from omegaconf import DictConfig

_REGISTRY: Dict[str, Type] = {}


def register_model(name: Optional[str] = None) -> Callable:
    """Decorator to register a model class under an optional alias.

    Usage::

        @register_model("edsr3d")
        class EDSR3D(Base3DSRModel):
            ...
    """
    def decorator(cls: Type) -> Type:
        key = name if name is not None else cls.__name__.lower()
        if key in _REGISTRY:
            raise KeyError(f"Model '{key}' is already registered.")
        _REGISTRY[key] = cls
        cls._registry_name = key
        return cls

    return decorator


def build_model(cfg: DictConfig) -> Any:
    """Instantiate a model from an OmegaConf config.

    The config must contain a ``model.name`` key that matches a registered
    model name.  The full ``model`` sub-config is forwarded to the
    model's ``__init__``.
    """
    name = cfg.model.name
    if name not in _REGISTRY:
        available = sorted(_REGISTRY.keys())
        raise KeyError(
            f"Unknown model '{name}'. Available models: {available}"
        )
    return _REGISTRY[name](cfg.model)


def list_models() -> list[str]:
    """Return a sorted list of all registered model names."""
    return sorted(_REGISTRY.keys())
