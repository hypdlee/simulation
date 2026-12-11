#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/newton
job_dir="$PWD/runs/newton"
source .venv-newton/bin/activate
export TERM=xterm
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1

run() {
  local label=$1 limit=$2 status
  shift 2
  printf '%q ' "$@" > "$job_dir/$label.command"
  printf '\n' >> "$job_dir/$label.command"
  timeout "$limit" "$@" 2>&1 | tee "$job_dir/$label.log"
  status=$?
  printf '%s\n' "$status" > "$job_dir/$label.status"
  return "$status"
}

run cuda 45 python -c 'import importlib.metadata as m, sys, torch; print(sys.executable, sys.version); print({x:m.version(x) for x in ("isaaclab", "newton", "mujoco-warp", "warp-lang", "torch")}); print(torch.version.cuda, torch.cuda.is_available(), torch.cuda.get_device_name()); print(torch.ones(4, device="cuda").sum().item())' || exit "$?"
run tasks 45 isaaclab list_envs || true
run physics 180 isaaclab train --rl_library rsl_rl --task Isaac-Cartpole --num_envs 16 --max_iterations 5 --viz none physics=newton_mjwarp || true
run camera_help 60 isaaclab train --task Isaac-Cartpole-Camera --help || true
