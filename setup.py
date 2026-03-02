from setuptools import setup, find_packages

setup(
    name="medical-sisr",
    version="1.0.0",
    description="Production-grade Medical Single Image Super-Resolution framework in pure PyTorch",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0.0",
        "torchvision>=0.15.0",
        "omegaconf>=2.3.0",
        "einops>=0.7.0",
        "nibabel>=5.0.0",
        "pydicom>=2.4.0",
        "SimpleITK>=2.3.0",
        "h5py>=3.9.0",
        "tifffile>=2023.7.0",
        "scikit-image>=0.21.0",
        "scipy>=1.11.0",
        "numpy>=1.24.0",
        "lpips>=0.1.4",
        "wandb>=0.16.0",
        "tqdm>=4.66.0",
        "rich>=13.0.0",
        "matplotlib>=3.7.0",
        "tensorboard>=2.14.0",
    ],
    entry_points={
        "console_scripts": [
            "medsisr-train=train:main",
            "medsisr-test=test:main",
            "medsisr-infer=infer:main",
        ],
    },
)
