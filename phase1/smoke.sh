#!/usr/bin/env bash
set -uo pipefail
cd "$(dirname "$0")"
mkdir -p runs/m0
{
  hostname
  nvidia-smi
  free -h
  df -h "$HOME"
  findmnt -T "$HOME" -o TARGET,SOURCE,FSTYPE
  command -v git uv python python3 isaaclab tmux || true
  cat /workspace/isaaclab/VERSION
  git -C /workspace/isaaclab -c safe.directory=/workspace/isaaclab rev-parse HEAD
  ls -ld /isaac-sim
  namei -l /isaac-sim/python.sh
  TERM=xterm timeout 15 isaaclab -p -c 'import sys, torch; print(sys.executable, sys.version, torch.__version__, torch.version.cuda); print(torch.ones(4, device="cuda").sum().item())'
  timeout 10 coder list -c 'workspace,status,stops next,daily cost'
  tmux ls
  .venv/bin/python cuda_smoke.py
} 2>&1 | tee runs/m0/server.log
