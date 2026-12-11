#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
source .venv-newton/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs/newton
timeout 35 python -c '
from isaaclab_rl.utils.pretrained_checkpoint import get_published_pretrained_checkpoint
path = get_published_pretrained_checkpoint("rsl_rl", "Isaac-Velocity-Flat-G1", "newtonmjwarp", "none", preset_names=())
if path is None:
    raise SystemExit(1)
print(f"CHECKPOINT={path}")
' 2>&1 | tee runs/newton/g1-controller.log
printf '%s\n' "$?" > runs/newton/g1-controller.status
