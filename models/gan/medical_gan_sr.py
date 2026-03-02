"""Medical GAN SR — EDSR3D generator with adversarial + clinical loss hooks."""
from __future__ import annotations

import torch
import torch.nn as nn
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..common import ResBlock3D, RCAB3D, make_upsampler_3d
from ..registry import register_model
from .discriminator3d import PatchDisc3D, FrequencyDisc3D


@register_model("medical_gan_sr")
class MedicalGANSR(Base3DSRModel):
    """Medical-safe GAN for 3-D SR.

    Generator: EDSR3D-style residual backbone with channel attention at
    the end of the body.  The model is generator-only; the discriminators
    are held in :attr:`patch_disc` and :attr:`freq_disc` for use by
    :class:`GANTrainer`.

    Design choices
    --------------
    - Spectral-normalised PatchGAN3D + frequency discriminator.
    - Generator uses RCAB3D (channel attention) as the final body block
      so the network focuses on medically relevant high-frequency detail.
    - No perceptual VGG loss (hallucination risk); clinical losses
      (L1 + edge + physics) are configured via the loss config.
    - ``dropout_p > 0`` enables MC-Dropout uncertainty at inference.

    Parameters (from config)
    ------------------------
    features : int, default 64
    num_blocks : int, default 16
    num_ca_blocks : int, default 4   (RCAB3D blocks appended after residuals)
    upsampler : str, default "voxel_shuffle"
    disc_features : int, default 32
    disc_layers : int, default 3
    use_freq_disc : bool, default True
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 64))
        n = int(getattr(cfg, "num_blocks", 16))
        nca = int(getattr(cfg, "num_ca_blocks", 4))
        up_mode = str(getattr(cfg, "upsampler", "voxel_shuffle"))
        df = int(getattr(cfg, "disc_features", 32))
        dl = int(getattr(cfg, "disc_layers", 3))
        use_freq = bool(getattr(cfg, "use_freq_disc", True))

        # Generator
        self.head = nn.Conv3d(self.in_channels, f, 3, padding=1)
        self.body = nn.Sequential(
            *[ResBlock3D(f, res_scale=0.1, dropout_p=self.dropout_p)
              for _ in range(n)],
            *[RCAB3D(f, reduction=16, dropout_p=self.dropout_p)
              for _ in range(nca)],
            nn.Conv3d(f, f, 3, padding=1),
        )
        self.up = make_upsampler_3d(f, self.scale, mode=up_mode)
        self.tail = nn.Conv3d(f, self.out_channels, 3, padding=1)

        # Discriminators (used only during GAN training)
        self.patch_disc = PatchDisc3D(self.out_channels, df, dl)
        self.freq_disc: nn.Module = (
            FrequencyDisc3D(self.out_channels, df) if use_freq
            else nn.Identity()
        )

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        feat = self.head(x)
        feat = feat + self.body(feat)
        return self.tail(self.up(feat))

    def discriminate(
        self, x: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        """Run both discriminators on a volume (real or SR).

        Returns
        -------
        patch_logit : spatial PatchGAN output.
        freq_logit : frequency discriminator output (or None if disabled).
        """
        p = self.patch_disc(x)
        f = self.freq_disc(x) if not isinstance(self.freq_disc, nn.Identity) else None
        return p, f
