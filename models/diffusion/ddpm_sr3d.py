"""3-D Conditional DDPM for medical SR (DDPM_SR3D)."""
from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from omegaconf import DictConfig

from ..base_model_3d import Base3DSRModel
from ..registry import register_model


def sinusoidal_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    """Sinusoidal time-step embedding."""
    half = dim // 2
    freqs = torch.exp(
        -math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half
    )
    args = t[:, None].float() * freqs[None]
    return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)


class TimeEmbedding(nn.Module):
    def __init__(self, dim: int) -> None:
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(dim, dim * 4),
            nn.SiLU(),
            nn.Linear(dim * 4, dim),
        )
        self.dim = dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        emb = sinusoidal_embedding(t, self.dim)
        return self.mlp(emb)


class ResBlock3DTime(nn.Module):
    """3-D ResBlock conditioned on time embedding and LR condition."""

    def __init__(
        self, in_ch: int, out_ch: int, time_dim: int, dropout: float = 0.1
    ) -> None:
        super().__init__()
        self.norm1 = nn.GroupNorm(max(1, in_ch // 8), in_ch)
        self.conv1 = nn.Conv3d(in_ch, out_ch, 3, padding=1)
        self.time_proj = nn.Linear(time_dim, out_ch)
        self.norm2 = nn.GroupNorm(max(1, out_ch // 8), out_ch)
        self.conv2 = nn.Sequential(
            nn.Dropout(dropout),
            nn.Conv3d(out_ch, out_ch, 3, padding=1),
        )
        self.skip = nn.Conv3d(in_ch, out_ch, 1) if in_ch != out_ch else nn.Identity()

    def forward(self, x: torch.Tensor, t_emb: torch.Tensor) -> torch.Tensor:
        h = F.silu(self.norm1(x))
        h = self.conv1(h)
        h = h + self.time_proj(t_emb)[:, :, None, None, None]
        h = F.silu(self.norm2(h))
        h = self.conv2(h)
        return h + self.skip(x)


class UNet3DDDPM(nn.Module):
    """3-D U-Net score network for DDPM SR.

    Conditioned on the LR volume (concatenated to the noisy HR input)
    and the time step.
    """

    def __init__(
        self,
        in_channels: int,
        cond_channels: int,
        features: int = 32,
        time_dim: int = 128,
    ) -> None:
        super().__init__()
        f = features
        self.time_emb = TimeEmbedding(time_dim)

        # Input: [noisy_hr | lr_upsampled] → 2*in_channels
        self.inp_conv = nn.Conv3d(in_channels + cond_channels, f, 3, padding=1)

        # Encoder
        self.enc1 = ResBlock3DTime(f, f, time_dim)
        self.down1 = nn.Conv3d(f, f * 2, 3, stride=2, padding=1)
        self.enc2 = ResBlock3DTime(f * 2, f * 2, time_dim)
        self.down2 = nn.Conv3d(f * 2, f * 4, 3, stride=2, padding=1)

        # Bottleneck
        self.bot = ResBlock3DTime(f * 4, f * 4, time_dim)

        # Decoder
        self.up2 = nn.ConvTranspose3d(f * 4, f * 2, 2, stride=2)
        self.dec2 = ResBlock3DTime(f * 4, f * 2, time_dim)
        self.up1 = nn.ConvTranspose3d(f * 2, f, 2, stride=2)
        self.dec1 = ResBlock3DTime(f * 2, f, time_dim)

        self.out_conv = nn.Conv3d(f, in_channels, 1)

    def forward(
        self, x_noisy: torch.Tensor, cond: torch.Tensor, t: torch.Tensor
    ) -> torch.Tensor:
        t_emb = self.time_emb(t)
        h = self.inp_conv(torch.cat([x_noisy, cond], dim=1))

        e1 = self.enc1(h, t_emb)
        e2 = self.enc2(self.down1(e1), t_emb)
        b = self.bot(self.down2(e2), t_emb)

        d2 = self.dec2(torch.cat([self.up2(b), e2], dim=1), t_emb)
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1), t_emb)
        return self.out_conv(d1)


@register_model("ddpm_sr3d")
class DDPMSR3D(Base3DSRModel):
    """3-D Conditional DDPM for medical SR.

    The LR volume (trilinearly upsampled) is used as conditioning.
    At training time, noise is added to the HR and the U-Net predicts ε.
    At inference, DDPM reverse sampling recovers SR from noise.

    Parameters (from config)
    ------------------------
    features : int, default 32
    time_dim : int, default 128
    num_timesteps : int, default 1000
    beta_start : float, default 1e-4
    beta_end : float, default 0.02
    """

    def __init__(self, cfg: DictConfig) -> None:
        super().__init__(cfg)
        f = int(getattr(cfg, "features", 32))
        time_dim = int(getattr(cfg, "time_dim", 128))
        T = int(getattr(cfg, "num_timesteps", 1000))
        b1 = float(getattr(cfg, "beta_start", 1e-4))
        b2 = float(getattr(cfg, "beta_end", 0.02))

        self.T = T
        self.net = UNet3DDDPM(self.out_channels, self.in_channels, f, time_dim)

        # Noise schedule
        betas = torch.linspace(b1, b2, T)
        alphas = 1.0 - betas
        alpha_bar = torch.cumprod(alphas, dim=0)
        self.register_buffer("betas", betas)
        self.register_buffer("alpha_bar", alpha_bar)
        self.register_buffer("sqrt_alpha_bar", alpha_bar.sqrt())
        self.register_buffer("sqrt_one_minus_ab", (1 - alpha_bar).sqrt())

    def q_sample(
        self,
        x_hr: torch.Tensor,
        t: torch.Tensor,
        noise: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Add noise to HR for training."""
        if noise is None:
            noise = torch.randn_like(x_hr)
        sab = self.sqrt_alpha_bar[t][:, None, None, None, None]
        smab = self.sqrt_one_minus_ab[t][:, None, None, None, None]
        x_t = sab * x_hr + smab * noise
        return x_t, noise

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        """Inference: full reverse diffusion from noise → SR."""
        sd, sh, sw = self.scale
        B, C, D, H, W = x.shape
        cond = F.interpolate(
            x, size=(D * sd, H * sh, W * sw),
            mode="trilinear", align_corners=False
        )

        # Start from pure noise
        x_t = torch.randn_like(cond)

        # DDPM sampling loop (full T steps)
        for t in reversed(range(self.T)):
            t_batch = torch.full((B,), t, device=x.device, dtype=torch.long)
            eps_pred = self.net(x_t, cond, t_batch)

            alpha_t = 1.0 - self.betas[t]
            ab_t = self.alpha_bar[t]
            ab_prev = self.alpha_bar[t - 1] if t > 0 else torch.ones(1, device=x.device)

            x0_pred = (x_t - self.sqrt_one_minus_ab[t] * eps_pred) / self.sqrt_alpha_bar[t]
            x0_pred = x0_pred.clamp(-3, 3)

            mean = (ab_prev.sqrt() * self.betas[t] * x0_pred
                    + alpha_t.sqrt() * (1 - ab_prev) * x_t) / (1 - ab_t)

            if t > 0:
                sigma = ((1 - ab_prev) / (1 - ab_t) * self.betas[t]).sqrt()
                x_t = mean + sigma * torch.randn_like(x_t)
            else:
                x_t = mean

        return x_t
