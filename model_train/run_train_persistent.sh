#!/usr/bin/env bash
# Start training so it survives SSH disconnects (use on node1).
# Easy stop: bash model_train/run_train_persistent.sh stop
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
CONFIG="${CONFIG:-$ROOT/model_train/config.yaml}"
LOG_DIR="$ROOT/model_train/logs"
PID_FILE="$LOG_DIR/train.pid"
LATEST_LOG="$LOG_DIR/train_latest.log"
PYTHON="$ROOT/venv311/bin/python"

read_config() {
  "$PYTHON" - "$CONFIG" <<'PY'
import sys, yaml
from pathlib import Path
config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(config.get("checkpoint_dir", ""))
print(config.get("feature_cache_dir", ""))
PY
}

mapfile -t CONFIG_PATHS < <(read_config)
CHECKPOINT_DIR="${CONFIG_PATHS[0]:-$ROOT/model_train/checkpoints_wespeaker_c400}"
CACHE_DIR="${CONFIG_PATHS[1]:-$ROOT/model_train/feature_cache}"

mkdir -p "$LOG_DIR" "$CHECKPOINT_DIR"

activate_venv() {
  # shellcheck disable=SC1091
  source "$ROOT/venv311/bin/activate"
}

if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: venv not found at $PYTHON"
  exit 1
fi

train_pids() {
  pgrep -f "model_train/train.py" 2>/dev/null || true
}

is_train_pid() {
  local pid="${1:-}"
  [[ -n "$pid" ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  tr '\0' ' ' </proc/"$pid"/cmdline 2>/dev/null | grep -qE 'model_train/train\.py'
}

is_running() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE")"
    if is_train_pid "$pid"; then
      return 0
    fi
    # PID file points to a dead process or an unrelated reused PID.
    rm -f "$PID_FILE"
  fi
  local pid
  pid="$(train_pids | head -1 || true)"
  is_train_pid "$pid"
}

cmd_start() {
  if is_running; then
    echo "Training already running."
    cmd_status
    exit 0
  fi
  rm -f "$PID_FILE"
  activate_venv
  TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
  LOG_FILE="$LOG_DIR/train_${TIMESTAMP}.log"
  ln -sf "$(basename "$LOG_FILE")" "$LATEST_LOG"
  echo "Starting training (survives SSH disconnect / laptop close)..."
  echo "Config: $CONFIG"
  echo "Log: $LOG_FILE"
  echo "Checkpoints: $CHECKPOINT_DIR"
  echo "Feature cache: $CACHE_DIR"
  export CUDA_VISIBLE_DEVICES=3
  if ! "$PYTHON" -c "import torch; assert torch.cuda.is_available(), 'CUDA not visible'"; then
    echo "ERROR: CUDA is not available on this node with CUDA_VISIBLE_DEVICES=3."
    echo "Run this on node1 and verify: nvidia-smi"
    exit 1
  fi
  # Honor config num_workers explicitly (avoid accidental overload if defaults change).
  TRAIN_WORKERS="$("$PYTHON" - "$CONFIG" <<'PY'
import sys, yaml
from pathlib import Path
print(yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8")).get("num_workers", 8))
PY
)"
  echo "DataLoader workers: $TRAIN_WORKERS"
  nohup env CUDA_VISIBLE_DEVICES=3 "$PYTHON" -u model_train/train.py \
    --config "$CONFIG" --auto-resume --num-workers "$TRAIN_WORKERS" >"$LOG_FILE" 2>&1 &
  echo $! >"$PID_FILE"
  sleep 2
  if is_running; then
    echo "OK — PID $(cat "$PID_FILE")"
    echo ""
    echo "Commands:"
    echo "  bash model_train/run_train_persistent.sh status   # running? cache? checkpoint?"
    echo "  bash model_train/run_train_persistent.sh log      # tail -f latest log"
    echo "  bash model_train/run_train_persistent.sh stop     # graceful stop (saves checkpoint)"
  else
    echo "ERROR: process exited immediately. Check log:"
    tail -30 "$LOG_FILE"
    rm -f "$PID_FILE"
    exit 1
  fi
}

cmd_status() {
  if is_running; then
    if [[ -f "$PID_FILE" ]]; then
      echo "Training RUNNING — PID $(cat "$PID_FILE")"
    else
      echo "Training RUNNING — PID $(train_pids | head -1)"
    fi
  else
    echo "Training NOT running."
  fi
  if [[ -L "$LATEST_LOG" || -f "$LATEST_LOG" ]]; then
    echo "Latest log: $LOG_DIR/$(readlink "$LATEST_LOG" 2>/dev/null || basename "$LATEST_LOG")"
    tail -5 "$LOG_DIR/train_latest.log" 2>/dev/null || true
  fi
  if [[ -d "$CACHE_DIR" ]]; then
  CACHE_COUNT="$(timeout 10 find "$CACHE_DIR" -name '*.pt' 2>/dev/null | wc -l | tr -d ' ')" || CACHE_COUNT=""
  if [[ -z "$CACHE_COUNT" ]]; then
    echo "Feature cache: 730k+ .pt files at $CACHE_DIR ($(du -sh "$CACHE_DIR" 2>/dev/null | cut -f1); count skipped — slow)"
  else
    echo "Feature cache: ${CACHE_COUNT} .pt files at $CACHE_DIR ($(du -sh "$CACHE_DIR" 2>/dev/null | cut -f1))"
  fi
  else
    echo "Feature cache: missing at $CACHE_DIR"
  fi
  LATEST_CKPT="$CHECKPOINT_DIR/checkpoint_latest.pt"
  BEST_CKPT="$CHECKPOINT_DIR/checkpoint_best.pt"
  if [[ -f "$LATEST_CKPT" ]]; then
    ls -lh "$LATEST_CKPT"
  else
    echo "Checkpoint: none yet at $LATEST_CKPT"
  fi
  if [[ -f "$BEST_CKPT" ]]; then
    ls -lh "$BEST_CKPT"
  fi
}

cmd_log() {
  if [[ -f "$LOG_DIR/train_latest.log" ]]; then
    tail -f "$LOG_DIR/train_latest.log"
  else
    echo "No log yet. Start with: bash model_train/run_train_persistent.sh start"
    exit 1
  fi
}

kill_train_tree() {
  local pid="${1:-}"
  if [[ -n "$pid" ]] && kill -0 "$pid" 2>/dev/null; then
    echo "Stopping training process tree (PID $pid)..."
    kill -INT "$pid" 2>/dev/null || true
    for _ in $(seq 1 30); do
      kill -0 "$pid" 2>/dev/null || { rm -f "$PID_FILE"; return 0; }
      sleep 1
    done
    echo "Graceful stop timed out; forcing shutdown..."
    pkill -TERM -P "$pid" 2>/dev/null || true
    kill -TERM "$pid" 2>/dev/null || true
    sleep 3
    pkill -KILL -P "$pid" 2>/dev/null || true
    kill -KILL "$pid" 2>/dev/null || true
  fi
  pkill -KILL -f "model_train/train.py" 2>/dev/null || true
  rm -f "$PID_FILE"
}

cmd_stop() {
  local pid=""
  if [[ -f "$PID_FILE" ]]; then
    pid="$(cat "$PID_FILE")"
  fi
  if [[ -z "$pid" ]] || ! is_train_pid "$pid"; then
    pid="$(train_pids | head -1 || true)"
  fi
  if [[ -z "$pid" ]]; then
    echo "No training process found."
    rm -f "$PID_FILE"
    exit 0
  fi
  kill_train_tree "$pid"
  if pgrep -f "model_train/train.py" >/dev/null 2>&1; then
    echo "WARNING: some train.py processes may still be running. Run: pkill -9 -f model_train/train.py"
    exit 1
  fi
  echo "Training stopped."
}

cmd_restart() {
  echo "Restarting training..."
  kill_train_tree "$(cat "$PID_FILE" 2>/dev/null || true)"
  sleep 2
  cmd_start
}

case "${1:-start}" in
  start) cmd_start ;;
  restart) cmd_restart ;;
  status) cmd_status ;;
  log) cmd_log ;;
  stop) cmd_stop ;;
  *)
    echo "Usage: $0 {start|restart|status|log|stop}"
    exit 1
    ;;
esac
