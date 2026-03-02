"""3-D Perceptual loss: slice-wise VGG feature matching."""
from __future__ import annotations

from typing import List

import torch
import torch.nn as nn
import torchvision.models as tvm


class PerceptualLoss3D(nn.Module):
    """Perceptual loss for 3-D volumes via slice-wise VGG features.

    Extracts features from 2-D axial slices (treating channels as RGB by
    repeating grayscale) and computes MSE between feature maps.

    Note: not recommended as primary loss for medical SR (hallucination
    risk).  Use as a secondary term at low weight (e.g. 0.01).

    Parameters
    ----------
    layer_names:
        VGG feature layer names to extract from.
    use_input_norm:
        Normalise inputs to ImageNet mean/std before extracting features.
    """

    def __init__(
        self,
        layer_names: List[str] = ("relu1_2", "relu2_2"),
        use_input_norm: bool = True,
    ) -> None:
        super().__init__()
        vgg = tvm.vgg19(weights=tvm.VGG19_Weights.DEFAULT).features
        # Map layer names to indices
        name_to_idx = {
            "relu1_1": 2, "relu1_2": 4,
            "relu2_1": 7, "relu2_2": 9,
            "relu3_1": 14, "relu3_2": 16,
        }
        max_idx = max(name_to_idx[n] for n in layer_names) + 1
        self.feature_net = nn.Sequential(*list(vgg.children())[:max_idx])
        self.extract_at = [name_to_idx[n] for n in layer_names]

        for p in self.parameters():
            p.requires_grad_(False)

        if use_input_norm:
            mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
            std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
            self.register_buffer("mean", mean)
            self.register_buffer("std", std)
        self.use_input_norm = use_input_norm

    def _preprocess(self, x: torch.Tensor) -> torch.Tensor:
        """Convert (B, 1, D, H, W) → (B*D, 3, H, W)."""
        B, C, D, H, W = x.shape
        slices = x.permute(0, 2, 1, 3, 4).reshape(B * D, C, H, W)
        if C == 1:
            slices = slices.repeat(1, 3, 1, 1)
        if self.use_input_norm:
            slices = (slices - self.mean) / self.std
        return slices

    def _extract(self, x: torch.Tensor) -> List[torch.Tensor]:
        features = []
        h = x
        for i, layer in enumerate(self.feature_net):
            h = layer(h)
            if i in self.extract_at:
                features.append(h)
        return features

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        pred_2d = self._preprocess(pred)
        target_2d = self._preprocess(target.detach())
        pred_feats = self._extract(pred_2d)
        target_feats = self._extract(target_2d)
        loss = sum(
            nn.functional.mse_loss(pf, tf)
            for pf, tf in zip(pred_feats, target_feats)
        )
        return loss
