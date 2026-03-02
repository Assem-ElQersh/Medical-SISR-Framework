"""Single-volume inference entry point.

Usage::

    python infer.py \\
        --config configs/mri/edsr3d_mri_x4.yaml \\
        --checkpoint checkpoints/edsr3d_best.pt \\
        --input patient_brain.nii.gz \\
        --output patient_brain_sr.nii.gz \\
        --uncertainty
"""
from __future__ import annotations

import argparse
import numpy as np
import torch
from pathlib import Path
from omegaconf import OmegaConf

import models
from models.registry import build_model
from inference.sliding_window import sliding_window_inference
from inference.uncertainty_infer import uncertainty_inference
from utils.checkpoint import load_checkpoint
from utils.spacing_utils import compute_output_spacing


def main():
    parser = argparse.ArgumentParser(description="Medical SISR single-volume inference")
    parser.add_argument("--config", required=True, help="Model config YAML")
    parser.add_argument("--checkpoint", required=True, help="Model checkpoint .pt")
    parser.add_argument("--input", required=True, help="Input volume (NIfTI/DICOM/TIFF)")
    parser.add_argument("--output", required=True, help="Output SR volume path")
    parser.add_argument("--uncertainty", action="store_true",
                        help="Also save variance map")
    parser.add_argument("--n_mc_samples", type=int, default=16,
                        help="MC-Dropout samples for uncertainty")
    parser.add_argument("--patch_size", type=int, default=None)
    parser.add_argument("--overlap", type=float, default=0.5)
    args = parser.parse_args()

    # Config
    base_cfg = OmegaConf.load("configs/base_medical.yaml")
    user_cfg = OmegaConf.load(args.config)
    cfg = OmegaConf.merge(base_cfg, user_cfg)

    patch_size = args.patch_size or int(cfg.inference.patch_size_3d)
    overlap = args.overlap
    scale = tuple(cfg.model.scale)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load model
    model = build_model(cfg)
    load_checkpoint(args.checkpoint, model, device=device)
    model = model.to(device)
    model.eval()

    # Load input
    inp = Path(args.input)
    volume = None
    voxel_spacing = None

    if inp.suffix in (".gz", ".nii") or inp.name.endswith(".nii.gz"):
        from data.loaders.nifti_loader import load_nifti, save_nifti
        volume, affine, voxel_spacing = load_nifti(inp)
        output_fn = lambda sr, sp: save_nifti(sr, affine, args.output, sp)
    elif inp.suffix in (".tif", ".tiff"):
        from data.loaders.tiff_loader import load_tiff_stack, save_tiff_stack
        volume, _ = load_tiff_stack(inp)
        voxel_spacing = np.array([1.0, 1.0, 1.0])
        output_fn = lambda sr, sp: save_tiff_stack(sr, args.output)
    elif inp.is_dir():
        from data.loaders.dicom_loader import load_dicom_series
        volume, voxel_spacing = load_dicom_series(inp)
        output_fn = lambda sr, sp: np.save(args.output, sr)
    else:
        raise ValueError(f"Unsupported input format: {inp.suffix}")

    # Normalise
    from data.transforms.normalization import build_normalizer
    norm_fn = build_normalizer(cfg.data.normalize)
    volume_norm = norm_fn(volume)

    # Convert to tensor
    lr_t = torch.from_numpy(volume_norm[None, None]).float()  # (1,1,D,H,W)

    # Inference
    if args.uncertainty:
        print(f"Running MC-Dropout inference with {args.n_mc_samples} samples...")
        mean, var = uncertainty_inference(
            lr_t, model,
            patch_size=patch_size,
            scale=scale,
            overlap=overlap,
            n_samples=args.n_mc_samples,
            device=device,
        )
        sr_vol = mean.squeeze().cpu().numpy()
        var_vol = var.squeeze().cpu().numpy()
    else:
        print("Running SR inference...")
        sr_t = sliding_window_inference(
            lr_t, model,
            patch_size=patch_size,
            scale=scale,
            overlap=overlap,
            device=device,
        )
        sr_vol = sr_t.squeeze().cpu().numpy()
        var_vol = None

    # Compute output spacing
    if voxel_spacing is not None:
        out_spacing = compute_output_spacing(voxel_spacing, scale)
    else:
        out_spacing = None

    # Save output
    output_fn(sr_vol, out_spacing)
    print(f"Saved SR output: {args.output}")

    if var_vol is not None:
        var_path = str(args.output).replace(".nii.gz", "_variance.nii.gz").replace(
            ".nii", "_variance.nii"
        )
        if inp.suffix in (".gz", ".nii") or inp.name.endswith(".nii.gz"):
            save_nifti(var_vol, affine, var_path, out_spacing)
        else:
            np.save(var_path + ".npy", var_vol)
        print(f"Saved uncertainty map: {var_path}")


if __name__ == "__main__":
    main()
