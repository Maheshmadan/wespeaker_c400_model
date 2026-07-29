#!/usr/bin/env bash
# Extract MUSAN (and optionally RIR) augmentation data on the server.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
MUSAN_ARCHIVE="${1:-$ROOT/data/musan.tar.gz}"
MUSAN_DIR="$ROOT/data/musan"
RIR_DIR="$ROOT/data/RIRS_NOISES"

echo "MUSAN archive: $MUSAN_ARCHIVE"
echo "MUSAN extract to: $MUSAN_DIR"

if [[ ! -f "$MUSAN_ARCHIVE" ]]; then
  echo "ERROR: MUSAN archive not found."
  echo "Upload from your PC:"
  echo "  scp C:/Users/DELL/Downloads/musan.tar.gz mpalash@prajna:$ROOT/data/"
  exit 1
fi

mkdir -p "$ROOT/data"
tar -xzf "$MUSAN_ARCHIVE" -C "$ROOT/data"
echo "MUSAN ready at $MUSAN_DIR"

if [[ -d "$RIR_DIR" ]]; then
  echo "RIR data found at $RIR_DIR"
else
  echo "RIR not found at $RIR_DIR"
  echo "Optional: download OpenSLR RIRS_NOISES and extract to $RIR_DIR"
  echo "  wget https://www.openslr.org/resources/28/rirs_noises.zip"
  echo "  unzip rirs_noises.zip -d $ROOT/data/"
fi
