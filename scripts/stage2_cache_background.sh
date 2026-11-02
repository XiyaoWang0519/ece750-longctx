#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p results
exec 9>results/stage2.lock
flock -n 9 || exit 1
state() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" > results/stage2.status; }
finish() {
  local code=$?
  trap - EXIT
  if [ "$code" != 0 ]; then state "FAILED exit=$code"; fi
  printf '%s\n' "$code" > results/stage2.exit
}
trap finish EXIT
export ECE750_ENV=${ECE750_ENV:-/tmp/$(id -un)/venv}
export HF_HOME=${HF_HOME:-/tmp/$(id -un)/hf}
export OMP_NUM_THREADS=10 MKL_NUM_THREADS=10
scratch_cache=/tmp/$(id -un)/ece750-cache
export TRITON_CACHE_DIR=$scratch_cache/triton TORCHINDUCTOR_CACHE_DIR=$scratch_cache/torchinductor
export CUDA_CACHE_PATH=$scratch_cache/cuda XDG_CACHE_HOME=$scratch_cache/xdg
mkdir -p "$TRITON_CACHE_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$CUDA_CACHE_PATH" "$XDG_CACHE_HOME"
export PYTHONUNBUFFERED=1 TOKENIZERS_PARALLELISM=false
state WAITING_FOR_GPU
for ((attempt=0;attempt<144;attempt++)); do
  active=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
  if [[ ! "$active" =~ [0-9] ]]; then
    set +e
    "$ECE750_ENV/bin/python" scripts/stage2_cache_compare.py
    run_code=$?
    set -e
    if [ "$run_code" = 0 ]; then exit 0; fi
    if [ "$run_code" != 75 ]; then exit "$run_code"; fi
    state WAITING_FOR_GPU
  fi
  sleep 600
done
exit 75
