"""Setup script for the DPO training workflow package."""

from setuptools import setup, find_packages

setup(
    name="nemo-dpo-training",
    version="0.1.0",
    description="Direct Preference Optimization training workflow using NVIDIA NeMo Aligner",
    python_requires=">=3.10",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    install_requires=[
        "torch>=2.1.0",
        "pytorch-lightning>=2.0.0",
        "omegaconf>=2.3.0",
        "hydra-core>=1.3.0",
        "numpy>=1.24.0",
        "tqdm>=4.65.0",
    ],
)
