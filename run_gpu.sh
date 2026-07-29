#!/bin/bash
# Run on node1 with the free RTX A6000 (GPU index 3)
export CUDA_VISIBLE_DEVICES=3

echo "=== GPU status (physical GPU 3) ==="
nvidia-smi -i 3

echo ""
echo "=== PyTorch GPU test ==="
python3 test_gpu.py
