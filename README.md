# Medical SISR Framework

A production-grade **Medical Single Image Super-Resolution** framework implemented in pure PyTorch from scratch.

## Key Design Principles

- **Fidelity over perception**: GANs are isolated with mandatory hallucination detection. Non-GAN models are the default.
- **Physics-first**: Every modality has a physics simulation module (Rician noise, k-space, Poisson, PSF).
- **3-D volumetric**: All models operate on `(B, C, D, H, W)` tensors natively.
- **Anisotropic spacing**: Scale is a 3-tuple `(sd, sh, sw)`, not a single integer.
- **Uncertainty quantification**: MC-Dropout, Deep Ensembles, and Conformal Prediction — required, not optional.
- **Clinical metrics**: Dice, radiomics stability, lesion size error, ROI sharpness — not just PSNR/SSIM.
- **Arbitrary scale**: MIASSR supports any `(sd, sh, sw)` at inference without retraining.
- **4GB VRAM**: AMP + gradient accumulation + sliding-window inference throughout.
- **Privacy**: No data leaves local infrastructure. DICOM anonymisation built in.

## Supported Modalities

| Modality | Dataset Examples | Physics Model | Default Scale |
|----------|-----------------|---------------|---------------|
| MRI T1/T2/FLAIR | IXI, HCP, BraTS | Rician + k-space | (4,1,1) z-axis |
| MRI fastMRI | fastMRI | k-space undersampling | (4,1,1) |
| CT | LUNA16, LIDC-IDRI | Poisson + beam-hardening | (2,2,2) |
| PET | OASIS-3 | Poisson + scatter | (1,1,1) |
| Fluorescence Microscopy | BBBC, custom | PSF (Gaussian/Airy/Gibson-Lanni) | (3,1,1) z-axis |
| Retinal OCT | PRIMAGE | Speckle + Rician | (2,1,1) axial |

## Model Families

### 3D CNN
| Model | Key Feature |
|-------|-------------|
| SRCNN3D | Pre-upsample + shallow conv |
| **EDSR3D** | No-BN residuals + VoxelShuffle ← **recommended baseline** |
| RCAN3D | Residual Channel Attention (3D SE) |
| RDN3D | Residual Dense Blocks |
| **DRFDCAN3D** | Feature distillation + channel attention (medically-tuned) |

### 3D Transformers
| Model | Key Feature |
|-------|-------------|
| SwinIR3D | W-MSA3D + SW-MSA3D shifted windows |
| UNETR-SR | ViT encoder + CNN decoder |
| Restormer3D | Transposed channel attention O(C²·DHW) |
| **RDVT3D** | Residual Dense Vision Transformer — dense inter-block connections |

### GAN Branch (Controlled)

> **Warning**: GANs must only be used with hallucination monitoring enabled.
> The `GANTrainer` checks hallucination scores every N epochs and emits a warning
> if the score exceeds 0.3. Never deploy a GAN model without uncertainty estimation.

| Model | Key Feature |
|-------|-------------|
| **MedicalGANSR** | EDSR3D generator + PatchGAN3D + frequency discriminator |
| **VolumetricGANSR** | Attention-ConvLSTM generator for global 3D structure |
| HallucinationDetector | Post-hoc gradient inconsistency map vs. bicubic baseline |

### Meta / Arbitrary-Scale SR
| Model | Key Feature |
|-------|-------------|
| **MIASSR** | Implicit MLP upsampling — supports any `(sd, sh, sw)` at inference |

### Physics-Informed (Phase 4)
| Model | Key Feature |
|-------|-------------|
| CARE | U-Net + Poisson/Gaussian noise model |
| DPSR3D | FFT HQS + DnCNN prior (known PSF) |
| UnrolledSR3D | Learned HQS unrolling |
| PSFNet | Learnable PSF deconvolution |
| kSpaceSR | MRI k-space data consistency |

### Diffusion/Score-Based (Phase 5)
| Model | Key Feature |
|-------|-------------|
| ScoreSR3D | NCSN++ + Langevin dynamics |
| DDPM_SR3D | 3D conditional U-Net DDPM |
| ColdDiffusionSR | Blur-reverse deterministic diffusion |

### Uncertainty (Phase 6)
| Model | Method |
|-------|--------|
| MCDropoutSR | Test-time dropout (N passes) |
| DeepEnsembleSR | K independent models |
| ConformalSR | Post-hoc coverage guarantee |

### Lightweight
| Model | Feature |
|-------|---------|
| MobileNet3D-SR | Depthwise separable 3D conv |
| KD-SR | Knowledge distillation from EDSR3D |

## Repository Structure

```
Medical SISR Framework/
├── configs/
│   ├── base_medical.yaml         # Base config (all modalities inherit)
│   ├── mri/                      # edsr3d_mri_x4, swinir3d, rcan3d, dpsr, diffusion
│   ├── ct/                       # edsr3d_ct_x2, physics_ct
│   ├── pet/                      # pet_sr
│   ├── microscopy/               # care_microscopy, isotropic_recon
│   └── oct/                      # oct_axial
│
├── data/
│   ├── loaders/                  # nifti, dicom (+anon), hdf5 (fastMRI), tiff
│   ├── datasets/                 # base + mri, ct, pet, microscopy, oct
│   ├── transforms/               # augmentation, normalization, patch_sampler
│   ├── physics/                  # mri, ct, pet physics + PSF + degradation pipeline
│   └── preprocessing/            # bias correction, skull strip, registration
│
├── models/
│   ├── base_model_3d.py          # Abstract Base3DSRModel
│   ├── registry.py               # @register_model + build_model
│   ├── common.py                 # VoxelShuffle, ResBlock3D, ChannelAttention3D, GDFN3D
│   ├── cnn3d/                    # SRCNN3D, EDSR3D, RCAN3D, RDN3D, DRFDCAN3D
│   ├── transformer3d/            # SwinIR3D, UNETR-SR, Restormer3D, RDVT3D
│   ├── physics_informed/         # CARE, DPSR3D, UnrolledSR3D, PSFNet, kSpaceSR
│   ├── diffusion/                # ScoreSR3D, DDPM_SR3D, ColdDiffusionSR
│   ├── uncertainty/              # MCDropoutSR, DeepEnsembleSR, ConformalSR
│   ├── lightweight3d/            # MobileNet3D-SR, KD-SR
│   ├── gan/                      # MedicalGANSR, VolumetricGANSR, HallucinationDetector
│   └── meta_sr/                  # MIASSR (arbitrary-scale implicit SR)
│
├── losses/                       # L1, L2, Charbonnier, SSIM, Physics, kSpace, NLL, Edge, TV
├── metrics/                      # PSNR3D, SSIM3D, NRMSE, HFEN, SNR, ECE, Evaluator, ClinicalEvaluator
├── trainers/                     # Base (AMP+accum), PSNR, Physics, Diffusion, SelfSup, GAN
├── inference/                    # Sliding window, Anisotropic, Uncertainty, Benchmark
├── utils/                        # Logger, Checkpoint, Visualization, DICOM, Spacing
│
├── train.py                      # python train.py --config configs/mri/edsr3d_mri_x4.yaml
├── test.py                       # python test.py  --config ... --checkpoint ...
├── infer.py                      # python infer.py --uncertainty --input volume.nii.gz
│
└── notebooks/
    ├── 01_modality_overview.ipynb
    ├── 02_physics_models.ipynb
    ├── 03_uncertainty_demo.ipynb
    └── 04_benchmark_results.ipynb
```

## Quick Start

```bash
# Install dependencies
pip install -r requirements.txt

# Train EDSR3D on MRI (anisotropic z ×4)
python train.py \
    --config configs/mri/edsr3d_mri_x4.yaml \
    data.root=/path/to/ixi

# Evaluate
python test.py \
    --config configs/mri/edsr3d_mri_x4.yaml \
    --checkpoint checkpoints/edsr3d_best.pt

# Single-volume inference with uncertainty
python infer.py \
    --config configs/mri/edsr3d_mri_x4.yaml \
    --checkpoint checkpoints/edsr3d_best.pt \
    --input patient.nii.gz \
    --output patient_sr.nii.gz \
    --uncertainty
```

## GAN Training (Controlled)

```bash
# Train MedicalGANSR — hallucination score logged every 5 epochs
python train.py \
    --config configs/mri/medical_gan_sr_mri.yaml \
    data.root=/path/to/ixi

# Check hallucination score threshold in GANTrainer (default: warn if > 0.3)
```

## Arbitrary-Scale Inference (MIASSR)

```bash
# Train at x4 anisotropic
python train.py --config configs/mri/miassr_mri.yaml data.root=/path/to/ixi

# Infer at a different scale (e.g. x2x2x2 isotropic) — no retraining needed
python infer.py \
    --config configs/mri/miassr_mri.yaml \
    --checkpoint checkpoints/miassr_best.pt \
    --input patient.nii.gz \
    --output patient_sr_222.nii.gz \
    model.scale=[2,2,2]
```

## OmegaConf Config Overrides

Any config value can be overridden from the command line:

```bash
python train.py --config configs/mri/edsr3d_mri_x4.yaml \
    model.num_blocks=24 \
    train.epochs=200 \
    data.batch_size=2 \
    train.grad_accum=8
```

## Uncertainty Interpretation

| Map | Meaning | Clinical Use |
|-----|---------|-------------|
| MC-Dropout variance | Epistemic (model) uncertainty | Flag regions where model is uncertain |
| Ensemble variance | Epistemic uncertainty | More reliable than MC-Dropout |
| Conformal interval | Guaranteed coverage (1-α) | Regulatory-grade uncertainty bounds |

## Loss Functions

| Loss | Formula | Use Case |
|------|---------|----------|
| `pixel` (L1/L2/Charbonnier) | `‖SR − HR‖` | Baseline fidelity |
| `ssim` | 1 − SSIM(SR, HR) | Perceptual structural similarity |
| `physics` | `‖A(SR) − LR‖²` | Any modality with known degradation A |
| `kspace` | `‖mask⊙(F(SR) − Y_obs)‖²` | MRI k-space data consistency |
| `psf` | `‖PSF⊛SR − obs‖²` | Microscopy deconvolution |
| `edge` | `‖\|∇SR\| − \|∇HR\|\|₁` | Edge sharpness preservation (3D Sobel) |
| `tv` | anisotropic TV(SR) | Noise regularisation, configurable per-axis |
| `nll` | NLL under Gaussian | Uncertainty-aware training |

## Clinical Downstream Metrics

Beyond PSNR/SSIM, use `ClinicalEvaluator` for downstream validation:

| Metric | Description | Target |
|--------|-------------|--------|
| `dice` | Dice coefficient after Otsu thresholding | Segmentation fidelity |
| `radiomics` | Mean first-order radiomics deviation (%) | Texture/feature stability |
| `lesion_size` | Relative lesion volume error (%) | Quantitative accuracy |
| `roi_sharpness` | Mean gradient magnitude within ROI | Edge detail in regions of interest |
| `sci` | Structural Consistency Index (slice-averaged) | Global structural preservation |

```python
from metrics import ClinicalEvaluator

evaluator = ClinicalEvaluator(metrics=["dice", "roi_sharpness", "sci"])
evaluator.update(sr_volume, hr_volume)
print(evaluator.summary())
```

## Citation

If you use this framework, please cite the relevant model papers:

- EDSR: Lim et al., "Enhanced Deep Residual Networks for Single Image Super-Resolution", CVPR 2017
- RCAN: Zhang et al., "Image Super-Resolution Using Very Deep Residual Channel Attention Networks", ECCV 2018
- RDN / RFDN: Liu et al., "Residual Feature Distillation Network for Lightweight Image SR", ECCV 2020
- SwinIR: Liang et al., "SwinIR: Image Restoration Using Swin Transformer", ICCV 2021
- LIIF / MIASSR: Chen et al., "Learning Continuous Image Representation with LIIF", CVPR 2021
- CARE: Weigert et al., "Content-Aware Image Restoration", Nature Methods 2018
- DPSR: Zhang et al., "Deep Plug-and-Play Super-Resolution", ICCV 2019

## License

MIT License. See the [LICENSE](LICENSE) file for details.
