"""Training entry point for Medical SISR Framework."""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch
from omegaconf import OmegaConf

import models  # registers all models
from models.registry import build_model
from losses.composite import build_losses
from data.transforms.normalization import build_normalizer
from data.physics.degradation_pipeline import MedicalDegradationPipeline


def build_dataset(cfg):
    """Build train/val datasets from config."""
    from data.datasets.mri_dataset import MRIDataset
    from data.datasets.ct_dataset import CTDataset
    from data.datasets.pet_dataset import PETDataset
    from data.datasets.microscopy_dataset import MicroscopyDataset
    from data.datasets.oct_dataset import OCTDataset

    modality = cfg.modality.lower()
    root = cfg.data.root
    patch_size = int(cfg.data.patch_size_3d)
    scale = tuple(cfg.model.scale)
    norm_fn = build_normalizer(cfg.data.normalize)

    pipeline_map = {
        "mri": MedicalDegradationPipeline.for_mri,
        "ct": MedicalDegradationPipeline.for_ct,
        "pet": MedicalDegradationPipeline.for_pet,
        "microscopy": MedicalDegradationPipeline.for_microscopy,
        "oct": MedicalDegradationPipeline.for_oct,
    }
    dataset_map = {
        "mri": MRIDataset,
        "ct": CTDataset,
        "pet": PETDataset,
        "microscopy": MicroscopyDataset,
        "oct": OCTDataset,
    }

    DSet = dataset_map[modality]
    degradation_fn = pipeline_map[modality]()

    common_kwargs = dict(
        root=root,
        patch_size=patch_size,
        scale=scale,
        normalize_fn=norm_fn,
        degradation_fn=degradation_fn,
    )
    train_ds = DSet(split="train", **common_kwargs)
    val_ds = DSet(split="val", **common_kwargs)
    return train_ds, val_ds


def build_trainer(cfg, model, train_loader, val_loader):
    """Build the appropriate trainer from config."""
    trainer_type = str(getattr(cfg.train, "trainer", "psnr")).lower()

    if trainer_type == "physics":
        from trainers.physics_trainer import PhysicsTrainer
        return PhysicsTrainer(model, cfg, train_loader, val_loader)
    elif trainer_type == "diffusion":
        from trainers.diffusion_trainer import DiffusionTrainer
        return DiffusionTrainer(model, cfg, train_loader, val_loader)
    elif trainer_type == "self_supervised":
        from trainers.self_supervised_trainer import SelfSupervisedTrainer
        return SelfSupervisedTrainer(model, cfg, train_loader, val_loader)
    else:
        from trainers.psnr_trainer import PSNRTrainer
        return PSNRTrainer(model, cfg, train_loader, val_loader)


def main():
    parser = argparse.ArgumentParser(description="Train Medical SISR model")
    parser.add_argument("--config", required=True, help="Path to YAML config")
    parser.add_argument("--resume", default=None, help="Resume from checkpoint")
    parser.add_argument(
        "overrides", nargs="*", help="OmegaConf overrides (key=value)"
    )
    args = parser.parse_args()

    # Load config
    base_cfg = OmegaConf.load("configs/base_medical.yaml")
    user_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(base_cfg, user_cfg)

    if args.overrides:
        cli_cfg = OmegaConf.from_dotlist(args.overrides)
        cfg = OmegaConf.merge(cfg, cli_cfg)

    print(OmegaConf.to_yaml(cfg))

    # Build model
    model = build_model(cfg)
    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Model: {cfg.model.name} | Parameters: {n_params:,}")

    # Build datasets
    train_ds, val_ds = build_dataset(cfg)
    print(f"Train patches: {len(train_ds)} | Val patches: {len(val_ds)}")

    from torch.utils.data import DataLoader
    train_loader = DataLoader(
        train_ds,
        batch_size=cfg.data.batch_size,
        shuffle=True,
        num_workers=cfg.data.num_workers,
        pin_memory=cfg.data.pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=1,
        shuffle=False,
        num_workers=cfg.data.num_workers,
    )

    # Build trainer
    trainer = build_trainer(cfg, model, train_loader, val_loader)

    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"Resumed from {args.resume} (epoch {trainer.start_epoch})")

    trainer.train()
    print("Training complete.")


if __name__ == "__main__":
    main()
