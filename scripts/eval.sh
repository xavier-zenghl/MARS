#!/bin/bash
set -e

MFFP_CKPT=${1:-"checkpoints/stage3_perception_score/best.pth"}
DQN_CKPT=${2:-"checkpoints/stage4_dqn/best.pth"}

echo "=== MARS Evaluation ==="

echo ">>> Single-view evaluation"
python -m mars.evaluate \
    --config configs/eval.yaml \
    --eval_mode single_view \
    --mffp_ckpt "${MFFP_CKPT}"

echo ">>> Active sensing evaluation"
python -m mars.evaluate \
    --config configs/eval.yaml \
    --eval_mode active_sensing \
    --mffp_ckpt "${MFFP_CKPT}" \
    --dqn_ckpt "${DQN_CKPT}"

echo "=== Evaluation complete ==="
