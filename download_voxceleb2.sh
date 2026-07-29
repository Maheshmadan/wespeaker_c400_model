#!/bin/bash
# Download full VoxCeleb2 (~346 GB) in background on node1.
# Monitor: tail -f download_voxceleb2.log

set -euo pipefail

cd "$(dirname "$0")"
PYTHON="${PYTHON:-/usr/local/bin/python3.11}"
OUT="${OUT:-data/voxceleb2}"
LOG="${LOG:-download_voxceleb2.log}"

mkdir -p "$OUT"

# Set HF_TOKEN in your shell before running, or: export HF_TOKEN=$(cat ~/.hf_token)
if [ -n "${HF_TOKEN:-}" ]; then
  export HF_TOKEN
  "$PYTHON" -c "from huggingface_hub import login; login(token='$HF_TOKEN', add_to_git_credential=False)" 2>/dev/null || true
fi

if ! "$PYTHON" -c "import huggingface_hub" 2>/dev/null; then
  echo "Installing huggingface_hub for $PYTHON..."
  "$PYTHON" -m pip install --user huggingface_hub
fi

echo "Starting VoxCeleb2 download at $(date)"
echo "Output: $OUT"
echo "Log: $LOG"

nohup env HF_TOKEN="${HF_TOKEN:-}" "$PYTHON" -u download_dataset.py \
  --metadata \
  --audio \
  --parts 15 \
  --output "$OUT" \
  >> "$LOG" 2>&1 &

echo "PID: $!"
echo "Monitor with: tail -f $LOG"
