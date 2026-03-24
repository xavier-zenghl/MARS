#!/bin/bash
set -e

echo "=== MARS Training Pipeline ==="

echo ">>> Stage 1: Movability Pre-training"
python -m mars.train_mffp --config configs/train_mffp.yaml --stage 1 --categories Laptop

echo ">>> Stage 2: Joint Parameter Training"
python -m mars.train_mffp --config configs/train_mffp.yaml --stage 2 --categories Laptop \
    --stage1_ckpt checkpoints/stage1_movability/best.pth

echo ">>> Stage 3: Perception Score Training"
python -m mars.train_mffp --config configs/train_mffp.yaml --stage 3 --categories Laptop \
    --stage2_ckpt checkpoints/stage2_joint_params/best.pth

echo ">>> Stage 4: DQN Training"
python -m mars.train_dqn --config configs/train_dqn.yaml \
    --mffp_ckpt checkpoints/stage3_perception_score/best.pth

echo "=== Training complete ==="
