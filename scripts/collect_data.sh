#!/bin/bash
set -e

URDF_DIR=${1:-"data/partnet_mobility"}
OUTPUT_DIR=${2:-"data"}
NUM_TRAIN=${3:-10000}
NUM_VAL=${4:-1000}
NUM_TEST=${5:-1000}

echo "=== MARS Data Collection ==="
echo "URDF dir: ${URDF_DIR}"
echo "Output dir: ${OUTPUT_DIR}"
echo "Samples: train=${NUM_TRAIN}, val=${NUM_VAL}, test=${NUM_TEST}"

python -m mars.datasets.data_collector \
    --config configs/default.yaml \
    --urdf_dir "${URDF_DIR}" \
    --output_dir "${OUTPUT_DIR}" \
    --categories all \
    --num_train "${NUM_TRAIN}" \
    --num_val "${NUM_VAL}" \
    --num_test "${NUM_TEST}"

echo "=== Data collection complete ==="
