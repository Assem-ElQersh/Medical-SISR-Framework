"""3-D sliding window inference with Gaussian-weighted overlap blending."""
from __future__ import annotations

from typing import Callable, Optional, Tuple, Union

import numpy as np
import torch
import torch.nn.functional as F


def _gaussian_weight_map(
    shape: Tuple[int, int, int], sigma: float = 0.125
) -> torch.Tensor:
    """Create a Gaussian importance weighting map for a patch."""
    D, H, W = shape
    coords_z = torch.linspace(-1, 1, D)
    coords_y = torch.linspace(-1, 1, H)
    coords_x = torch.linspace(-1, 1, W)
    ZZ, YY, XX = torch.meshgrid(coords_z, coords_y, coords_x, indexing="ij")
    w = torch.exp(-(XX ** 2 + YY ** 2 + ZZ ** 2) / (2 * sigma ** 2))
    return w


def sliding_window_inference(
    volume: torch.Tensor,
    model: Callable,
    patch_size: int = 32,
    scale: Tuple[int, int, int] = (4, 1, 1),
    overlap: float = 0.5,
    batch_size: int = 1,
    device: Optional[torch.device] = None,
    use_gaussian: bool = True,
) -> torch.Tensor:
    """3-D sliding window inference.

    Tiles the input volume with overlapping patches, runs the model on
    each patch, and blends the outputs with Gaussian weighting to avoid
    discontinuities at patch boundaries.

    Parameters
    ----------
    volume : ``(1, 1, D, H, W)`` or ``(1, D, H, W)`` LR tensor.
    model : Callable ``(B, 1, d, h, w) → (B, 1, d*sd, h*sh, w*sw)``.
    patch_size : Cubic patch edge length.
    scale : ``(sd, sh, sw)`` upsampling factors.
    overlap : Overlap fraction between adjacent patches (0.5 = 50%).
    batch_size : Number of patches to forward simultaneously.
    device : Device for inference.
    use_gaussian : Weight patches by Gaussian (smoother boundaries).

    Returns
    -------
    torch.Tensor
        SR volume ``(1, 1, D*sd, H*sh, W*sw)``.
    """
    if volume.dim() == 4:
        volume = volume.unsqueeze(0)

    if device is None:
        # Use the model's device if deterministic, else fall back to CUDA
        try:
            device = next(iter(model.parameters())).device
        except StopIteration:
            device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Move model to device
    model = model.to(device)

    B, C, D, H, W = volume.shape
    sd, sh, sw = scale
    ps = patch_size
    stride = max(1, int(ps * (1 - overlap)))

    out_D, out_H, out_W = D * sd, H * sh, W * sw
    out_ps_d, out_ps_h, out_ps_w = ps * sd, ps * sh, ps * sw

    output = torch.zeros(B, C, out_D, out_H, out_W)
    weights = torch.zeros(B, 1, out_D, out_H, out_W)

    if use_gaussian:
        w_map = _gaussian_weight_map((out_ps_d, out_ps_h, out_ps_w)).float()
    else:
        w_map = torch.ones(out_ps_d, out_ps_h, out_ps_w)
    w_map = w_map[None, None]  # (1,1,d,h,w)

    # Collect all patch corners
    patches = []
    for d0 in range(0, max(1, D - ps + 1), stride):
        d0 = min(d0, D - ps)
        for h0 in range(0, max(1, H - ps + 1), stride):
            h0 = min(h0, H - ps)
            for w0 in range(0, max(1, W - ps + 1), stride):
                w0 = min(w0, W - ps)
                patches.append((d0, h0, w0))

    # Process in micro-batches
    model.eval()
    with torch.no_grad():
        for start in range(0, len(patches), batch_size):
            batch_coords = patches[start:start + batch_size]
            patch_batch = torch.stack([
                volume[:, :, d0:d0+ps, h0:h0+ps, w0:w0+ps]
                for d0, h0, w0 in batch_coords
            ]).squeeze(1).to(device)  # (bsz, C, ps, ps, ps)

            out_batch = model(patch_batch)
            if isinstance(out_batch, tuple):
                out_batch = out_batch[0]
            out_batch = out_batch.cpu()

            for idx, (d0, h0, w0) in enumerate(batch_coords):
                od0, oh0, ow0 = d0 * sd, h0 * sh, w0 * sw
                patch_out = out_batch[idx:idx+1]  # (1, C, d_out, h_out, w_out)
                output[:, :, od0:od0+out_ps_d, oh0:oh0+out_ps_h, ow0:ow0+out_ps_w] += (
                    patch_out * w_map
                )
                weights[:, :, od0:od0+out_ps_d, oh0:oh0+out_ps_h, ow0:ow0+out_ps_w] += w_map

    output = output / (weights + 1e-8)
    return output
