# MARS: Multimodal Active Robotic Sensing for Articulated Characterization

[![arXiv](https://img.shields.io/badge/arXiv-2407.01191-b31b1b.svg)](https://arxiv.org/abs/2407.01191)
[![Conference](https://img.shields.io/badge/IJCAI-2024-blue.svg)](https://www.ijcai.org/proceedings/2024/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9](https://img.shields.io/badge/Python-3.9-3776AB.svg)](https://www.python.org/downloads/release/python-390/)
[![PyTorch 2.0](https://img.shields.io/badge/PyTorch-2.0-EE4C2C.svg)](https://pytorch.org/)

[Paper (arXiv)](https://arxiv.org/abs/2407.01191) | [Code](https://github.com/robhlzeng/MARS)

## 📝 Abstract

Precise perception of articulated objects is vital for empowering service robots. Recent studies mainly focus on point cloud, a single-modal approach, often neglecting vital texture and lighting details and assuming ideal conditions like optimal viewpoints, unrepresentative of real-world scenarios. To address these limitations, we introduce **MARS**, a novel framework for articulated object characterization. It features a multi-modal fusion module utilizing multi-scale RGB features to enhance point cloud features, coupled with reinforcement learning-based active sensing for autonomous optimization of observation viewpoints. In experiments conducted with various articulated object instances from the PartNet-Mobility dataset, our method outperformed current state-of-the-art methods in joint parameter estimation accuracy. Additionally, through active sensing, MARS further reduces errors, demonstrating enhanced efficiency in handling suboptimal viewpoints.

<p align="center">
  <img src="docs/images/framework.png" width="800">
</p>

## 🔧 Installation

### Requirements

- Python 3.9
- PyTorch 2.0
- CUDA 11.8
- SAPIEN >= 3.0

```bash
# Clone repository
git clone https://github.com/robhlzeng/MARS.git
cd Mars

# Create conda environment
conda env create -f environment.yaml
conda activate mars

# Install pointnet2_ops (requires CUDA toolkit)
pip install git+https://github.com/erikwijmans/Pointnet2_PyTorch.git#subdirectory=pointnet2_ops_lib

# Install package
pip install -e .
```

## 📦 Data Preparation

### 1. Download PartNet-Mobility Dataset

Register at [SAPIEN](https://sapien.ucsd.edu/) to obtain an access token, then run:

```bash
# Set your SAPIEN access token
export SAPIEN_ACCESS_TOKEN="your_token_here"

# Download all required models (898 models across 13 categories)
python tools/download_data.py --output_dir data/partnet_mobility

# Or download specific categories
python tools/download_data.py --output_dir data/partnet_mobility --categories Door,Laptop

# Adjust parallel workers (default: 4)
python tools/download_data.py --output_dir data/partnet_mobility --workers 8
```

### 2. Collect Training Data

Data collection follows the paper's "Seg and Select" pipeline: for each sample, a single link (part) is selected, and only that link's point cloud is extracted via segmentation masking. The full RGB image is preserved alongside the per-part point cloud.

```bash
# Stage 1 data: randomly select any link (both movable and static parts)
# This provides movability labels for pre-training
python -m mars.datasets.data_collector \
    --urdf_dir data/partnet_mobility \
    --output_dir data \
    --num_train 10000 --num_val 1000 --num_test 1000

# Stage 2 data: only collect movable parts (--movable_only)
python -m mars.datasets.data_collector \
    --urdf_dir data/partnet_mobility \
    --output_dir data_movable \
    --num_train 10000 --num_val 1000 --num_test 1000 \
    --movable_only

# Collect specific categories only
python -m mars.datasets.data_collector \
    --urdf_dir data/partnet_mobility \
    --output_dir data \
    --categories Door,Laptop \
    --num_train 100 --num_val 20 --num_test 20
```

Each sample directory contains:
```text
train/Door/00000/
├── rgb_00.png ... rgb_15.png      # Full RGB images (16 viewpoints)
├── points_00.npy ... points_15.npy  # Selected link's point cloud (4096, 3)
└── meta.json                      # Includes movable, link_name, link_id
```

Views where the target link has fewer than 64 visible pixels are marked invalid (zero point cloud) to filter out poor-visibility angles.

## 🚀 Training

### Full Pipeline (4 stages)

```bash
bash scripts/train.sh
```

### Individual Stages

```bash
# Stage 1: Movability pre-training
# Uses data with both movable and static parts for binary movability classification
python -m mars.train_mffp --config configs/train_mffp.yaml --stage 1

# Stage 2: Joint parameter training (freeze movability decoder)
# Uses --movable_only data so all point clouds are movable parts
python -m mars.train_mffp --config configs/train_mffp.yaml --stage 2 \
    --stage1_ckpt checkpoints/stage1_movability/best.pth

# Stage 3: Perception score training (freeze all except score decoder)
python -m mars.train_mffp --config configs/train_mffp.yaml --stage 3 \
    --stage2_ckpt checkpoints/stage2_joint_params/best.pth

# Stage 4: DQN active sensing
python -m mars.train_dqn --config configs/train_dqn.yaml \
    --mffp_ckpt checkpoints/stage3_perception_score/best.pth
```

## 📊 Evaluation

```bash
# Single-view evaluation (Table 1 & 2)
python -m mars.evaluate --eval_mode single_view \
    --mffp_ckpt checkpoints/stage3_perception_score/best.pth

# Active sensing evaluation (Table 3)
python -m mars.evaluate --eval_mode active_sensing \
    --mffp_ckpt checkpoints/stage3_perception_score/best.pth \
    --dqn_ckpt checkpoints/stage4_dqn/best.pth
```

## 📁 Project Structure

```text
Mars/
├── mars/
│   ├── models/          # MFFP, MLDM, PointNet++, ResNet18, Decoders, DQN
│   ├── datasets/        # Per-part data collection (with segmentation) and loading
│   ├── envs/            # SAPIEN environment with segmentation rendering
│   ├── utils/           # Metrics, logging, config
│   ├── train_mffp.py    # MFFP training (stages 1-3)
│   ├── train_dqn.py     # DQN training (stage 4)
│   └── evaluate.py      # Evaluation script
├── configs/             # YAML configuration files
├── scripts/             # Shell scripts for data collection, training, evaluation
└── tools/               # Data download utilities
```

## 🙏 Acknowledgements

This project builds upon several excellent open-source projects:
- [SAPIEN](https://sapien.ucsd.edu/) for the articulated object simulation platform
- [Pointnet2_PyTorch](https://github.com/erikwijmans/Pointnet2_PyTorch) for the PointNet++ implementation
- [PyTorch](https://pytorch.org/) as the deep learning framework

## 📄 Citation

```bibtex
@inproceedings{ijcai2024p181,
  title     = {MARS: Multimodal Active Robotic Sensing for Articulated Characterization},
  author    = {Zeng, Hongliang and Zhang, Ping and Wu, Chengjiong and Wang, Jiahua and Ye, Tingyu and Li, Fang},
  booktitle = {Proceedings of the Thirty-Third International Joint Conference on
               Artificial Intelligence, {IJCAI-24}},
  publisher = {International Joint Conferences on Artificial Intelligence Organization},
  pages     = {1634--1642},
  year      = {2024},
  month     = {8},
  doi       = {10.24963/ijcai.2024/181},
  url       = {https://doi.org/10.24963/ijcai.2024/181},
}
```

## ⚖️ License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.
