#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv-newton/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs/newton
if (( $# == 0 )); then set -- rgb depth; fi
for modality in "$@"; do
  nvidia-smi --query-gpu=timestamp,memory.used --format=csv -lms 100 > "runs/newton/$modality-gpu.csv" &
  sampler=$!
  trap 'kill "$sampler" 2>/dev/null || true' EXIT
  timeout 120 python scripts/newton_camera.py "$modality" runs/newton 2>&1 | tee "runs/newton/$modality.log"
  printf '%s\n' "$?" > "runs/newton/$modality.status"
  kill "$sampler" 2>/dev/null || true
  wait "$sampler" 2>/dev/null || true
  trap - EXIT
done
