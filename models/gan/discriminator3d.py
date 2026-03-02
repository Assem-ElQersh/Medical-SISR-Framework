"""3-D PatchGAN discriminator with spectral normalisation and frequency head."""
from __future__ import annotations

from typing import List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _sn_conv(in_c: int, out_c: int, k: int = 4, s: int = 2, p: int = 1) -> nn.Module:
    return nn.utils.spectral_norm(nn.Conv3d(in_c, out_c, k, s, p, bias=False))


class PatchDisc3D(nn.Module):
    """3-D PatchGAN discriminator with spectral normalisation.

    Classifies overlapping 3-D patches as real / fake so the generator
    cannot create hallucinated structures in any local region.

    Architecture: strided-conv cascade → 1×1×1 output (logit per patch).

    Parameters
    ----------
    in_channels:
        Input channels (1 for single-modality SR).
    base_features:
        Feature channels at first layer (doubles per stage).
    n_layers:
        Number of downsampling stages (default 3).
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_features: int = 32,
        n_layers: int = 3,
    ) -> None:
        super().__init__()
        layers: List[nn.Module] = [
            _sn_conv(in_channels, base_features, k=4, s=2, p=1),
            nn.LeakyReLU(0.2, inplace=True),
        ]
        nf = base_features
        for _ in range(n_layers - 1):
            nf_next = min(nf * 2, 256)
            layers += [
                _sn_conv(nf, nf_next, k=4, s=2, p=1),
                nn.InstanceNorm3d(nf_next, affine=True),
                nn.LeakyReLU(0.2, inplace=True),
            ]
            nf = nf_next
        layers += [
            _sn_conv(nf, nf, k=4, s=1, p=1),
            nn.InstanceNorm3d(nf, affine=True),
            nn.LeakyReLU(0.2, inplace=True),
            _sn_conv(nf, 1, k=4, s=1, p=1),
        ]
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class FrequencyDisc3D(nn.Module):
    """Frequency-domain discriminator head.

    Applies 3-D FFT to both real and SR volumes, then discriminates in
    the log-magnitude spectrum.  This penalises frequency-domain artefacts
    (ringing, aliasing) that spatial discriminators may miss.

    Parameters
    ----------
    in_channels:
        Input channels of the spatial volume.
    base_features:
        Feature channels of the spectral discriminator.
    """

    def __init__(
        self,
        in_channels: int = 1,
        base_features: int = 32,
    ) -> None:
        super().__init__()
        self.disc = PatchDisc3D(
            in_channels=in_channels * 2,  # log-magnitude + phase
            base_features=base_features,
            n_layers=2,
        )

    def _to_freq(self, x: torch.Tensor) -> torch.Tensor:
        """Return (log-magnitude, normalised-phase) as a 2-channel tensor."""
        f = torch.fft.fftn(x, dim=(-3, -2, -1))
        mag = torch.log1p(f.abs())
        phase = f.angle() / 3.14159  # normalise to [-1, 1]
        return torch.cat([mag, phase], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.disc(self._to_freq(x))
