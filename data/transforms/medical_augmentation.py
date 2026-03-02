"""Medical-safe 3-D augmentation pipeline."""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


class MedicalAugmentation:
    """Physics-plausible 3-D augmentation for medical SR patches.

    All augmentations are designed to be anatomically safe:

    - Rotations are limited to ±``rotation_deg`` degrees.
    - Elastic deformations use smooth Gaussian displacement fields.
    - Intensity augmentation models realistic scanner variability.
    - Flipping is restricted to user-specified axes.

    Parameters
    ----------
    rotation_deg:
        Maximum rotation angle (degrees). Default 15° keeps anatomy
        recognisable.
    elastic:
        Enable elastic deformation.
    elastic_sigma:
        Smoothing sigma for displacement field (voxels).
    elastic_alpha:
        Displacement magnitude scaling factor.
    gamma_range:
        ``(low, high)`` for random gamma intensity augmentation.
    flip_axes:
        List of spatial axes to randomly flip (0=D, 1=H, 2=W).
    bias_field:
        Enable simulated MR bias field.
    bias_field_order:
        Polynomial order for bias field simulation.
    p:
        Probability of applying each augmentation independently.
    """

    def __init__(
        self,
        rotation_deg: float = 15.0,
        elastic: bool = True,
        elastic_sigma: float = 5.0,
        elastic_alpha: float = 50.0,
        gamma_range: Tuple[float, float] = (0.7, 1.5),
        flip_axes: List[int] = (0,),
        bias_field: bool = True,
        bias_field_order: int = 3,
        p: float = 0.5,
    ) -> None:
        self.rotation_deg = rotation_deg
        self.elastic = elastic
        self.elastic_sigma = elastic_sigma
        self.elastic_alpha = elastic_alpha
        self.gamma_range = gamma_range
        self.flip_axes = list(flip_axes)
        self.bias_field = bias_field
        self.bias_field_order = bias_field_order
        self.p = p

    def __call__(
        self, sample: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Apply augmentation to a ``{"lr": ..., "hr": ...}`` sample dict.

        The same spatial transform is applied to both LR and HR to
        preserve the correspondence.  Intensity augmentation is applied
        only to HR (LR is derived from HR post-augmentation if needed,
        or augmented independently for paired inputs).
        """
        rng = np.random.default_rng()
        lr = sample["lr"].numpy()   # (1, D, H, W)
        hr = sample["hr"].numpy()

        # -------- spatial augmentations (identical for LR and HR) --------
        if rng.random() < self.p:
            angle = rng.uniform(-self.rotation_deg, self.rotation_deg)
            lr = self._rotate(lr, angle)
            hr = self._rotate(hr, angle)

        if self.elastic and rng.random() < self.p:
            field = self._elastic_field(hr.shape[1:])
            lr = self._apply_elastic(lr, field)
            hr = self._apply_elastic(hr, field)

        for ax in self.flip_axes:
            if rng.random() < self.p:
                lr = np.flip(lr, axis=ax + 1).copy()
                hr = np.flip(hr, axis=ax + 1).copy()

        # -------- intensity augmentations (HR only, then derive LR) ------
        if rng.random() < self.p:
            hr = self._gamma_augment(hr, rng)

        if self.bias_field and rng.random() < self.p:
            hr = self._add_bias_field(hr, rng)

        sample["lr"] = torch.from_numpy(lr).float()
        sample["hr"] = torch.from_numpy(hr).float()
        return sample

    # ------------------------------------------------------------------
    # Spatial transforms
    # ------------------------------------------------------------------

    def _rotate(self, vol: np.ndarray, angle_deg: float) -> np.ndarray:
        """Rotate around the depth axis by ``angle_deg`` degrees."""
        t = torch.from_numpy(vol[np.newaxis]).float()  # (1,1,D,H,W)
        theta = math.radians(angle_deg)
        cos_a, sin_a = math.cos(theta), math.sin(theta)
        rot = torch.tensor([
            [cos_a, -sin_a, 0.0],
            [sin_a,  cos_a, 0.0],
            [0.0,    0.0,   1.0],
        ], dtype=torch.float32)
        # Build 3-D affine (only rotate H-W plane)
        aff = torch.zeros(1, 3, 4)
        aff[0, :3, :3] = torch.eye(3)
        aff[0, 1, 1] = cos_a
        aff[0, 1, 2] = -sin_a
        aff[0, 2, 1] = sin_a
        aff[0, 2, 2] = cos_a
        grid = F.affine_grid(aff, t.shape, align_corners=False)
        out = F.grid_sample(t, grid, mode="bilinear", align_corners=False,
                            padding_mode="border")
        return out.squeeze(0).numpy()

    def _elastic_field(
        self, shape: Tuple[int, int, int]
    ) -> np.ndarray:
        """Generate a smooth 3-D displacement field of shape ``(3, D, H, W)``."""
        from scipy.ndimage import gaussian_filter
        D, H, W = shape
        noise = np.random.randn(3, D, H, W).astype(np.float32)
        for i in range(3):
            noise[i] = gaussian_filter(noise[i], sigma=self.elastic_sigma)
        noise /= (np.abs(noise).max() + 1e-8)
        return noise * self.elastic_alpha

    def _apply_elastic(
        self, vol: np.ndarray, field: np.ndarray
    ) -> np.ndarray:
        D, H, W = vol.shape[1:]
        t = torch.from_numpy(vol[np.newaxis]).float()  # (1,1,D,H,W)
        # Normalise displacement field to [-1,1] grid coordinates
        sizes = torch.tensor([W, H, D], dtype=torch.float32)
        fd = torch.from_numpy(field)  # (3,D,H,W)
        # Identity grid
        zz = torch.linspace(-1, 1, D)
        yy = torch.linspace(-1, 1, H)
        xx = torch.linspace(-1, 1, W)
        gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
        grid_base = torch.stack([gx, gy, gz], dim=-1)[np.newaxis]  # (1,D,H,W,3)
        disp = fd.permute(1, 2, 3, 0)[np.newaxis]  # (1,D,H,W,3)
        disp[..., 0] /= (W / 2)
        disp[..., 1] /= (H / 2)
        disp[..., 2] /= (D / 2)
        grid = (grid_base + disp).clamp(-1, 1)
        out = F.grid_sample(t, grid, mode="bilinear", align_corners=False,
                            padding_mode="border")
        return out.squeeze(0).numpy()

    # ------------------------------------------------------------------
    # Intensity transforms
    # ------------------------------------------------------------------

    def _gamma_augment(
        self, vol: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        gamma = float(rng.uniform(*self.gamma_range))
        vol_min = vol.min()
        vol_shift = vol - vol_min
        vol_max = vol_shift.max()
        if vol_max < 1e-8:
            return vol
        vol_norm = vol_shift / vol_max
        return (np.power(np.clip(vol_norm, 0, None), gamma) * vol_max + vol_min).astype(np.float32)

    def _add_bias_field(
        self, vol: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        """Add a smooth multiplicative polynomial bias field."""
        _, D, H, W = vol.shape
        zz = np.linspace(-1, 1, D)
        yy = np.linspace(-1, 1, H)
        xx = np.linspace(-1, 1, W)
        ZZ, YY, XX = np.meshgrid(zz, yy, xx, indexing="ij")
        bias = np.ones((D, H, W), dtype=np.float32)
        order = self.bias_field_order
        for i in range(order + 1):
            for j in range(order + 1 - i):
                for k in range(order + 1 - i - j):
                    coef = float(rng.uniform(-0.2, 0.2))
                    bias += coef * (XX ** i) * (YY ** j) * (ZZ ** k)
        bias = np.clip(bias, 0.5, 1.5)
        return (vol * bias[np.newaxis]).astype(np.float32)
