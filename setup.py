from setuptools import find_packages, setup

setup(
    name="mars",
    version="0.1.0",
    description="MARS: Multimodal Active Robotic Sensing for Articulated Characterization",
    packages=find_packages(),
    python_requires=">=3.9",
    install_requires=[
        "torch>=2.0",
        "torchvision",
        "numpy",
        "scipy",
        "pyyaml",
        "tqdm",
        "wandb",
        "open3d",
        "transforms3d",
    ],
)
