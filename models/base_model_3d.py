"""Abstract base class for all 3-D medical super-resolution models."""
from __future__ import annotations

import abc
from typing import Optional, Tuple, Union

import torch
import torch.nn as nn
from omegaconf import DictConfig

# Anisotropic scale can be a single int (isotropic) or a (sd, sh, sw) tuple.
Scale = Union[int, Tuple[int, int, int]]


def _normalise_scale(scale: Union[int, list, tuple]) -> Tuple[int, int, int]:
    """Convert int or list/tuple to a (sd, sh, sw) tuple."""
    if isinstance(scale, int):
        return (scale, scale, scale)
    scale = tuple(scale)
    if len(scale) != 3:
        raise ValueError(f"scale must be int or 3-tuple, got {scale}")
    return scale


class Base3DSRModel(nn.Module, abc.ABC):
    """Abstract base for all Medical-SISR 3-D models.

    Sub-classes must implement :meth:`forward_features` which takes a
    ``(B, C, D, H, W)`` tensor and returns an SR tensor of the same
    dtype.  The public :meth:`forward` wrapper handles the optional
    uncertainty path.

    Parameters
    ----------
    cfg:
        OmegaConf model sub-config.  Expected keys (all optional with
        sensible defaults):

        - ``in_channels`` (int, default 1)
        - ``out_channels`` (int, default 1)
        - ``scale`` (int | list[int], default 1)
        - ``voxel_spacing`` (list[float], default [1.0, 1.0, 1.0])
        - ``dropout_p`` (float, default 0.0)  used for MC-Dropout
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__()
        self.in_channels: int = int(getattr(cfg, "in_channels", 1))
        self.out_channels: int = int(getattr(cfg, "out_channels", 1))
        self.scale: Tuple[int, int, int] = _normalise_scale(
            getattr(cfg, "scale", 1)
        )
        self.voxel_spacing: Tuple[float, float, float] = tuple(
            float(v) for v in getattr(cfg, "voxel_spacing", [1.0, 1.0, 1.0])
        )
        self.dropout_p: float = float(getattr(cfg, "dropout_p", 0.0))

    # ------------------------------------------------------------------
    # Abstract interface
    # ------------------------------------------------------------------

    @abc.abstractmethod
    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Core SR inference.

        Parameters
        ----------
        x:
            Low-resolution input of shape ``(B, C, D, H, W)``.

        Returns
        -------
        torch.Tensor
            Super-resolved output of shape
            ``(B, C, D*sd, H*sh, W*sw)``.
        """

    # ------------------------------------------------------------------
    # Public forward
    # ------------------------------------------------------------------

    def forward(
        self,
        x: torch.Tensor,
        uncertainty: bool = False,
        n_samples: int = 8,
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        """Run SR inference, optionally with MC-Dropout uncertainty.

        Parameters
        ----------
        x:
            Input volume ``(B, C, D, H, W)``.
        uncertainty:
            If ``True`` and ``dropout_p > 0``, run ``n_samples`` stochastic
            forward passes and return ``(mean, variance)`` maps.
        n_samples:
            Number of MC-Dropout samples (ignored when ``uncertainty=False``).

        Returns
        -------
        torch.Tensor | tuple[torch.Tensor, torch.Tensor]
            SR output, or ``(mean, variance)`` pair when
            ``uncertainty=True``.
        """
        if uncertainty and self.dropout_p > 0.0:
            return self._mc_forward(x, n_samples)
        return self.forward_features(x)

    # ------------------------------------------------------------------
    # MC-Dropout path
    # ------------------------------------------------------------------

    def _mc_forward(
        self, x: torch.Tensor, n_samples: int
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Activate dropout at inference and accumulate statistics."""
        self._enable_dropout()
        preds = torch.stack(
            [self.forward_features(x) for _ in range(n_samples)], dim=0
        )
        self._disable_dropout()
        mean = preds.mean(0)
        var = preds.var(0)
        return mean, var

    def _enable_dropout(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Dropout3d) or isinstance(m, nn.Dropout):
                m.train()

    def _disable_dropout(self) -> None:
        for m in self.modules():
            if isinstance(m, nn.Dropout3d) or isinstance(m, nn.Dropout):
                m.eval()

    # ------------------------------------------------------------------
    # Helpers
    # ------------------------------------------------------------------

    @property
    def scale_d(self) -> int:
        return self.scale[0]

    @property
    def scale_h(self) -> int:
        return self.scale[1]

    @property
    def scale_w(self) -> int:
        return self.scale[2]

    def output_shape(
        self, input_shape: Tuple[int, int, int]
    ) -> Tuple[int, int, int]:
        """Return expected output spatial shape given input ``(D, H, W)``."""
        d, h, w = input_shape
        return (d * self.scale_d, h * self.scale_h, w * self.scale_w)

    def extra_repr(self) -> str:
        return (
            f"in_channels={self.in_channels}, "
            f"out_channels={self.out_channels}, "
            f"scale={self.scale}, "
            f"voxel_spacing={self.voxel_spacing}"
        )
