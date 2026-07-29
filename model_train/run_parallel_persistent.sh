#!/usr/bin/env bash
# Start training on node1 (survives laptop close).
#
# Usage (on node1):
#   bash model_train/run_parallel_persistent.sh start                 # FAST: train only
#   bash model_train/run_parallel_persistent.sh start-with-precompute # train + precompute (slow I/O)
#   bash model_train/run_parallel_persistent.sh status
#   bash model_train/run_parallel_persistent.sh log-train
#   bash model_train/run_parallel_persistent.sh stop
# Fill cache separately when training is idle:
#   bash model_train/run_precompute_persistent.sh start
#   python model_train/precompute_features.py --val-only
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
CONFIG="${CONFIG:-$ROOT/model_train/config.yaml}"
PYTHON="$ROOT/venv311/bin/python"
SCRIPT_DIR="$ROOT/model_train"

read_parallel_workers() {
  "$PYTHON" - "$CONFIG" <<'PY'
import sys, yaml
from pathlib import Path
config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(config.get("parallel_train_workers", 22))
print(config.get("parallel_precompute_workers", 36))
PY
}

mapfile -t WORKERS < <(read_parallel_workers)
TRAIN_WORKERS="${WORKERS[0]:-22}"
PRECOMPUTE_WORKERS="${WORKERS[1]:-36}"
LOG_DIR="$ROOT/model_train/logs"

wait_for_pid() {
  local label="$1" pid="$2" log_file="$3" match="$4"
  local attempt
  for attempt in $(seq 1 30); do
    if kill -0 "$pid" 2>/dev/null && tr '\0' ' ' </proc/"$pid"/cmdline 2>/dev/null | grep -qE "$match"; then
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "ERROR: $label exited during startup. Check:"
      tail -40 "$log_file"
      return 1
    fi
    sleep 2
  done
  if kill -0 "$pid" 2>/dev/null; then
    return 0
  fi
  echo "ERROR: $label failed to start. Check:"
  tail -40 "$log_file"
  return 1
}

cmd_start() {
  echo "=== Parallel mode on node1 (train + precompute) ==="
  echo "Train DataLoader workers: $TRAIN_WORKERS"
  echo "Precompute workers: $PRECOMPUTE_WORKERS"
  echo "Checkpoints: model_train/checkpoints_wespeaker_c400/checkpoint_latest.pt (every 500 steps)"
  echo "Best model:  model_train/checkpoints_wespeaker_c400/checkpoint_best.pt"
  echo ""

  export CUDA_VISIBLE_DEVICES=3
  if ! "$PYTHON" -c "import torch; assert torch.cuda.is_available()"; then
    echo "ERROR: CUDA not available. Run on node1 with GPU 3."
    exit 1
  fi

  # Stop any previous jobs cleanly before fresh start.
  bash "$SCRIPT_DIR/run_train_persistent.sh" stop 2>/dev/null || true
  bash "$SCRIPT_DIR/run_precompute_persistent.sh" stop 2>/dev/null || true
  sleep 2

  # Start training first so cache indexing + step 1 are not competing with precompute.
  TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
  LOG_FILE="$LOG_DIR/train_${TIMESTAMP}.log"
  ln -sf "$(basename "$LOG_FILE")" "$LOG_DIR/train_latest.log"
  mkdir -p "$LOG_DIR"

  echo "Starting training with --num-workers $TRAIN_WORKERS --auto-resume..."
  nohup env CUDA_VISIBLE_DEVICES=3 "$PYTHON" -u model_train/train.py \
    --config "$CONFIG" --auto-resume --num-workers "$TRAIN_WORKERS" >"$LOG_FILE" 2>&1 &
  TRAIN_PID=$!
  echo "$TRAIN_PID" >"$LOG_DIR/train.pid"

  if ! wait_for_pid "training" "$TRAIN_PID" "$LOG_FILE" 'model_train/train\.py'; then
    exit 1
  fi
  echo "Training OK — PID $TRAIN_PID"

  echo ""
  echo "Waiting 3 min before precompute (avoids NFS/CPU thrash during first training steps)..."
  sleep 180

  WORKERS="$PRECOMPUTE_WORKERS" bash "$SCRIPT_DIR/run_precompute_persistent.sh" start
  echo ""
  echo "Both jobs started. Safe to close laptop / disconnect VPN."
  echo "  bash model_train/run_parallel_persistent.sh status"
  echo "  bash model_train/run_parallel_persistent.sh log-train"
  echo "  bash model_train/run_parallel_persistent.sh log-precompute"
  echo "  bash model_train/run_parallel_persistent.sh stop"
}

cmd_status() {
  echo "=== Training ==="
  bash "$SCRIPT_DIR/run_train_persistent.sh" status
  echo ""
  echo "=== Precompute ==="
  bash "$SCRIPT_DIR/run_precompute_persistent.sh" status
}

cmd_stop() {
  echo "Stopping training (saves checkpoint if mid-epoch)..."
  bash "$SCRIPT_DIR/run_train_persistent.sh" stop || true
  echo "Stopping precompute..."
  bash "$SCRIPT_DIR/run_precompute_persistent.sh" stop || true
  echo "Done."
}

cmd_start_train_only() {
  echo "=== Train-only fast mode (no precompute — max training speed) ==="
  echo "Train DataLoader workers: $TRAIN_WORKERS"
  echo "Config: train_cached_only + cache read-only + SpecAug-only aug"
  echo ""

  export CUDA_VISIBLE_DEVICES=3
  if ! "$PYTHON" -c "import torch; assert torch.cuda.is_available()"; then
    echo "ERROR: CUDA not available. Run on node1 with GPU 3."
    exit 1
  fi

  bash "$SCRIPT_DIR/run_train_persistent.sh" stop 2>/dev/null || true
  bash "$SCRIPT_DIR/run_precompute_persistent.sh" stop 2>/dev/null || true
  sleep 2

  TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
  LOG_FILE="$LOG_DIR/train_${TIMESTAMP}.log"
  ln -sf "$(basename "$LOG_FILE")" "$LOG_DIR/train_latest.log"
  mkdir -p "$LOG_DIR"

  echo "Starting training with --num-workers $TRAIN_WORKERS --auto-resume..."
  nohup env CUDA_VISIBLE_DEVICES=3 "$PYTHON" -u model_train/train.py \
    --config "$CONFIG" --auto-resume --num-workers "$TRAIN_WORKERS" >"$LOG_FILE" 2>&1 &
  TRAIN_PID=$!
  echo "$TRAIN_PID" >"$LOG_DIR/train.pid"

  if ! wait_for_pid "training" "$TRAIN_PID" "$LOG_FILE" 'model_train/train\.py'; then
    exit 1
  fi

  echo "Training OK — PID $TRAIN_PID"
  echo "Run precompute separately when training is done or on another node:"
  echo "  bash model_train/run_precompute_persistent.sh start"
  echo "  bash model_train/run_parallel_persistent.sh log-train"
}

case "${1:-start}" in
  # Default: train only. Parallel precompute thrashes home-disk I/O and kills step rate.
  start|start-train-only) cmd_start_train_only ;;
  start-with-precompute) cmd_start ;;
  status) cmd_status ;;
  stop) cmd_stop ;;
  log-train) bash "$SCRIPT_DIR/run_train_persistent.sh" log ;;
  log-precompute) bash "$SCRIPT_DIR/run_precompute_persistent.sh" log ;;
  *)
    echo "Usage: $0 {start|start-train-only|start-with-precompute|status|stop|log-train|log-precompute}"
    exit 1
    ;;
esac
