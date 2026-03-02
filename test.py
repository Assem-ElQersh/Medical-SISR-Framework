"""Evaluation entry point."""
from __future__ import annotations

import argparse
from pathlib import Path

import torch
from omegaconf import OmegaConf

import models
from models.registry import build_model
from inference.benchmark import run_benchmark
from utils.checkpoint import load_checkpoint


def main():
    parser = argparse.ArgumentParser(description="Evaluate Medical SISR model")
    parser.add_argument("--config", required=True)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--output_csv", default="results.csv")
    args = parser.parse_args()

    base_cfg = OmegaConf.load("configs/base_medical.yaml")
    user_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(base_cfg, user_cfg)

    model = build_model(cfg)
    load_checkpoint(args.checkpoint, model)
    model.eval()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    from train import build_dataset
    from torch.utils.data import DataLoader
    _, val_ds = build_dataset(cfg)
    val_loader = DataLoader(val_ds, batch_size=1, shuffle=False, num_workers=4)

    results = run_benchmark(
        {cfg.model.name: model},
        val_loader,
        scale=tuple(cfg.model.scale),
        patch_size=int(cfg.inference.patch_size_3d),
        overlap=float(cfg.inference.overlap),
        device=device,
    )

    # Save CSV
    import csv
    with open(args.output_csv, "w", newline="") as f:
        writer = csv.writer(f)
        header = ["model"] + list(next(iter(results.values())).keys())
        writer.writerow(header)
        for name, metrics in results.items():
            writer.writerow([name] + list(metrics.values()))

    print(f"Results saved to {args.output_csv}")


if __name__ == "__main__":
    main()
