#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
source .venv-newton/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
mkdir -p runs/newton
checkpoint=${1:?Provide a Cartpole checkpoint from the Newton smoke run}
timeout 120 isaaclab train --rl_library rsl_rl --task Isaac-Cartpole --num_envs 16 \
  --max_iterations 2 --viz none --checkpoint "$checkpoint" --resume_optimizer_state \
  physics=newton_mjwarp 2>&1 | tee runs/newton/resume.log
