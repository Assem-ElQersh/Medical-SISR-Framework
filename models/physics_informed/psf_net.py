"""PSFNet: SR network with learnable PSF deconvolution layer."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import ResBlock3D, make_upsampler_3d
from ..registry import register_model


class LearnablePSF3D(nn.Module):
    """Learnable 3-D PSF as a depthwise convolution.

    The PSF kernel is initialised as a Gaussian and trained end-to-end.
    It acts as the forward model: y = PSF ⊛ x↓
    """

    def __init__(self, channels: int, kernel_size: int = 7) -> None:
        super().__init__()
        ks = kernel_size
        # Initialise with a Gaussian kernel
        k = self._gaussian_kernel(ks)
        weight = k[None, None].expand(channels, 1, ks, ks, ks).clone()
        self.weight = nn.Parameter(weight)
        self.channels = channels
        self.pad = ks // 2

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.conv3d(x, self.weight, padding=self.pad, groups=self.channels)

    @staticmethod
    def _gaussian_kernel(size: int, sigma: float = 1.5) -> torch.Tensor:
        half = size // 2
        z = torch.arange(-half, half + 1, dtype=torch.float32)
        g = torch.exp(-z ** 2 / (2 * sigma ** 2))
        k3d = torch.einsum("i,j,k->ijk", g, g, g)
        return k3d / k3d.sum()


@register_model("psf_net")
class PSFNet(Base3DSRModel):
    """PSF-aware SR network with learnable deconvolution prior.

    The network infers HR from LR by folding in an explicit learnable PSF:

    1. Upsample LR → tentative HR (trilinear).
    2. Apply learnable PSF to tentative HR (forward model).
    3. Compute residual to observed LR.
    4. Use residual + tentative HR as input to a ResNet reconstruction.

    The PSF can also be frozen (pre-estimated from calibration data).

    Parameters (from config)
    ------------------------
    features : int, default 64
    num_blocks : int, default 12
    psf_size : int, default 7
    freeze_psf : bool, default False
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 64))
        nb = int(getattr(cfg, "num_blocks", 12))
        ps = int(getattr(cfg, "psf_size", 7))
        freeze = bool(getattr(cfg, "freeze_psf", False))
        up_mode = str(getattr(cfg, "upsampler", "voxel_shuffle"))

        self.psf = LearnablePSF3D(self.in_channels, ps)
        if freeze:
            for p in self.psf.parameters():
                p.requires_grad_(False)

        # Input: [lr_upsampled | psf(lr_upsampled)] → 2C channels
        self.head = nn.Conv3d(self.in_channels * 2, f, 3, padding=1)
        self.body = nn.Sequential(
            *[ResBlock3D(f, res_scale=0.1, dropout_p=self.dropout_p)
              for _ in range(nb)],
            nn.Conv3d(f, f, 3, padding=1),
        )
        self.up = make_upsampler_3d(f, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(f, self.out_channels, 3, padding=1)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        sd, sh, sw = self.scale
        B, C, D, H, W = x.shape
        x_up = F.interpolate(
            x, size=(D * sd, H * sh, W * sw),
            mode="trilinear", align_corners=False
        )
        psf_out = self.psf(x_up)

        feat = self.head(torch.cat([x_up, psf_out], dim=1))
        feat = feat + self.body(feat)
        return self.tail(self.up(feat))
