#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
mkdir -p runs/m0
export MUJOCO_GL=egl
nvidia-smi --query-gpu=timestamp,memory.used --format=csv -lms 100 > runs/m0/camera-gpu.csv &
sampler=$!
trap 'kill "$sampler" 2>/dev/null || true; wait "$sampler" 2>/dev/null || true' EXIT
timeout 25 .venv/bin/python collect.py runs/m0 --camera-test 2>&1 | tee runs/m0/camera.log
