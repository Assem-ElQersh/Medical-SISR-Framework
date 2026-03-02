"""Multi-model benchmark runner."""
from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

import torch
from torch.utils.data import DataLoader
from omegaconf import DictConfig

from metrics.evaluator import Evaluator
from .sliding_window import sliding_window_inference


def run_benchmark(
    models: Dict[str, torch.nn.Module],
    data_loader: DataLoader,
    scale: tuple = (4, 1, 1),
    patch_size: int = 32,
    overlap: float = 0.5,
    metrics: List[str] = ("psnr", "ssim", "nrmse", "hfen"),
    device: Optional[torch.device] = None,
    data_range: float = 1.0,
) -> Dict[str, Dict[str, float]]:
    """Evaluate multiple models on the same dataset and return a comparison table.

    Parameters
    ----------
    models : Dict mapping model name → model.
    data_loader : Validation DataLoader.
    scale : Upsampling scale.
    metrics : Metrics to compute.
    device : Inference device.

    Returns
    -------
    results : Dict mapping model name → metric dict.
    """
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    results = {}
    for name, model in models.items():
        model.eval()
        evaluator = Evaluator(metrics=list(metrics), data_range=data_range)

        with torch.no_grad():
            for batch in data_loader:
                lr = batch["lr"].to(device)
                hr = batch["hr"].to(device)
                pred = sliding_window_inference(
                    lr, model, patch_size=patch_size,
                    scale=scale, overlap=overlap, device=device
                ).to(device)
                evaluator.update(pred, hr)

        results[name] = evaluator.summary()
        print(f"{name}: {results[name]}")

    return results
