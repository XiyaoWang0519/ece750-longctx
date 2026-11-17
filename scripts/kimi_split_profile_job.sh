#!/usr/bin/env bash
# Submit through gpu-submit; directory must contain a frozen source.sha256.
set -euo pipefail
: "${KIMI_SPLIT_DIR:?Set isolated frozen profile directory}"
: "${KIMI_PYTHON:?Set checked CUDA Python interpreter}"
cd "$KIMI_SPLIT_DIR"
sha256sum -c source.sha256
export TMPDIR="$KIMI_SPLIT_DIR"
export PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=12
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=12
export TRITON_CACHE_DIR="$KIMI_SPLIT_DIR/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$KIMI_SPLIT_DIR/torchinductor-cache"
test ! -e profile.jsonl
printf 'RUNNING\n' > status
trap 'code=$?; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > status; fi' EXIT
nvidia-smi > nvidia-smi.txt
"$KIMI_PYTHON" -m pip freeze > environment.txt
# Each --threads configuration runs serially under one host lease. CPU+CUDA
# overlap happens only inside explicitly named split_concurrent measurements.
timeout --signal=TERM --kill-after=15s 900s taskset -c 0-11 "$KIMI_PYTHON" -u bench/kimi_split_profile.py \
  --device cuda --output profile.jsonl --contexts 1024 4096 16384 --validation-contexts 8192 \
  --threads 1 4 12 --fractions .1 1 --block-sizes 128 4096 --cpu-shares 0 .25 .5 1 \
  --warmup 2 --repeats 5 --max-seconds 840
"$KIMI_PYTHON" analysis/kimi_split_cost.py profile.jsonl --output cost-summary.json
printf 'COMPLETE\n' > status
