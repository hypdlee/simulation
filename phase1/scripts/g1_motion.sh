#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv-newton/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
checkpoint=${1:?Provide the path printed by g1_controller.sh}
mkdir -p runs/newton
timeout 150 python -m scripts.g1_motion "$checkpoint" runs/newton "${@:2}" 2>&1 | tee runs/newton/g1-motion.log
