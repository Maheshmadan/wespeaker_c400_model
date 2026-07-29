#!/usr/bin/env bash
# Background feature precompute — survives SSH disconnect (run on node1).
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
CONFIG="${CONFIG:-$ROOT/model_train/config.yaml}"
LOG_DIR="$ROOT/model_train/logs"
PID_FILE="$LOG_DIR/precompute.pid"
LATEST_LOG="$LOG_DIR/precompute_latest.log"
PYTHON="$ROOT/venv311/bin/python"
WORKERS="${WORKERS:-}"

read_workers() {
  if [[ -n "$WORKERS" ]]; then
    echo "$WORKERS"
    return
  fi
  "$PYTHON" - "$CONFIG" <<'PY'
import sys, yaml
from pathlib import Path
config = yaml.safe_load(Path(sys.argv[1]).read_text(encoding="utf-8"))
print(config.get("parallel_precompute_workers", config.get("precompute_workers", 36)))
PY
}

PRECOMPUTE_WORKERS="$(read_workers)"

mkdir -p "$LOG_DIR"

if [[ ! -x "$PYTHON" ]]; then
  echo "ERROR: venv not found at $PYTHON"
  exit 1
fi

precompute_pids() {
  pgrep -f "model_train/precompute_features.py" 2>/dev/null || true
}

is_precompute_pid() {
  local pid="${1:-}"
  [[ -n "$pid" ]] || return 1
  kill -0 "$pid" 2>/dev/null || return 1
  tr '\0' ' ' </proc/"$pid"/cmdline 2>/dev/null | grep -qE 'model_train/precompute_features\.py'
}

is_running() {
  if [[ -f "$PID_FILE" ]]; then
    local pid
    pid="$(cat "$PID_FILE")"
    if is_precompute_pid "$pid"; then
      return 0
    fi
    rm -f "$PID_FILE"
  fi
  local pid
  pid="$(precompute_pids | head -1 || true)"
  is_precompute_pid "$pid"
}

cmd_start() {
  if is_running; then
    echo "Precompute already running."
    cmd_status
    exit 0
  fi
  rm -f "$PID_FILE"
  TIMESTAMP="$(date +%Y%m%d_%H%M%S)"
  LOG_FILE="$LOG_DIR/precompute_${TIMESTAMP}.log"
  ln -sf "$(basename "$LOG_FILE")" "$LATEST_LOG"
  echo "Starting background precompute (workers=$PRECOMPUTE_WORKERS)..."
  echo "Log: $LOG_FILE"
  nohup "$PYTHON" -u model_train/precompute_features.py \
    --config "$CONFIG" --train-only --workers "$PRECOMPUTE_WORKERS" >"$LOG_FILE" 2>&1 &
  echo $! >"$PID_FILE"
  sleep 2
  if is_running; then
    echo "OK — PID $(cat "$PID_FILE")"
  else
    echo "ERROR: precompute exited immediately. Check log:"
    tail -30 "$LOG_FILE"
    rm -f "$PID_FILE"
    exit 1
  fi
}

cmd_status() {
  if is_running; then
    echo "Precompute RUNNING — PID $(cat "$PID_FILE" 2>/dev/null || precompute_pids | head -1)"
  else
    echo "Precompute NOT running."
  fi
  if [[ -L "$LATEST_LOG" || -f "$LATEST_LOG" ]]; then
    echo "Latest log: $LOG_DIR/$(readlink "$LATEST_LOG" 2>/dev/null || basename "$LATEST_LOG")"
    tail -5 "$LOG_DIR/precompute_latest.log" 2>/dev/null || true
  fi
}

cmd_log() {
  tail -f "$LOG_DIR/precompute_latest.log"
}

cmd_stop() {
  local pid=""
  [[ -f "$PID_FILE" ]] && pid="$(cat "$PID_FILE")"
  if [[ -z "$pid" ]] || ! is_precompute_pid "$pid"; then
    pid="$(precompute_pids | head -1 || true)"
  fi
  if [[ -z "$pid" ]]; then
    echo "No precompute process found."
    rm -f "$PID_FILE"
    exit 0
  fi
  echo "Stopping precompute PID $pid..."
  kill -TERM "$pid" 2>/dev/null || true
  pkill -TERM -P "$pid" 2>/dev/null || true
  sleep 3
  kill -KILL "$pid" 2>/dev/null || true
  pkill -KILL -f "model_train/precompute_features.py" 2>/dev/null || true
  rm -f "$PID_FILE"
  echo "Precompute stopped (safe to restart; skips already-cached files)."
}

case "${1:-start}" in
  start) cmd_start ;;
  status) cmd_status ;;
  log) cmd_log ;;
  stop) cmd_stop ;;
  *)
    echo "Usage: $0 {start|status|log|stop}"
    exit 1
    ;;
esac
