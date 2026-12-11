#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/phase1:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
source phase1/.venv-newton/bin/activate
checkpoint=${G1_CHECKPOINT_FILE:-$(sed -n 's/^CHECKPOINT=//p' phase1/runs/newton/g1-controller.log)}
test -f "$checkpoint"
asset=${G1_ASSET_FILE:-phase2/runs/assets/g1_minimal.usd}
if [[ ! -f "$asset" ]]; then
  mkdir -p "$(dirname "$asset")"
  source_url=$(python -c 'import json; print(json.load(open("phase2/configs/pilot.json"))["asset_url"])')
  cached=$(find /tmp -maxdepth 5 -name g1_minimal.usd -print -quit)
  temp=$(mktemp "$(dirname "$asset")/.g1-asset.XXXXXX")
  trap 'unlink "$temp" 2>/dev/null || true' EXIT
  if [[ -f "$cached" ]]; then
    cp "$cached" "$temp"
  else
    curl -fLSs --max-time 25 "$source_url" -o "$temp"
  fi
  expected=$(python -c 'import json; print(json.load(open("phase2/configs/pilot.json"))["asset_sha256"])')
  printf '%s  %s\n' "$expected" "$temp" | sha256sum --check --status
  mv -n "$temp" "$asset"
fi
mode=${1:?Pass contact, armchair, incident, or extended}
output=${2:?Pass a persistent run directory}
shift 2
mkdir -p "$output"
timeout 160 python -m phase2.run "$mode" "$output" --asset-file "$asset" --checkpoint "$checkpoint" "$@" 2>&1 | tee "$output/run.log"
