#!/usr/bin/env bash
# Run one frozen bounded development batch through gpu-submit.
set -euo pipefail
: "${KIMI_SPLIT_DIR:?Set isolated frozen directory}"
: "${KIMI_PYTHON:?Set checked CUDA Python}"
: "${KIMI_MODEL_DIR:?Set the fixed BF16 checkpoint}"
cd "$KIMI_SPLIT_DIR"
sha256sum -c source.sha256
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=12 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=12
export TMPDIR="$KIMI_SPLIT_DIR"
export HF_MODULES_CACHE="$KIMI_SPLIT_DIR/hf-modules"
export TRITON_CACHE_DIR="$KIMI_SPLIT_DIR/triton-cache"
export TORCHINDUCTOR_CACHE_DIR="$KIMI_SPLIT_DIR/torchinductor-cache"
test ! -e coordinator-status
printf 'RUNNING_COMPONENTS\n' > coordinator-status
trap 'code=$?; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > coordinator-status; fi' EXIT
lscpu > cpu-topology.txt
env KIMI_TEST_CUDA=1 timeout --signal=TERM --kill-after=10s 180s "$KIMI_PYTHON" \
  -m unittest discover -s tests -p 'test_kimi*.py' > tests.log 2>&1
timeout --signal=TERM --kill-after=10s 180s "$KIMI_PYTHON" -u bench/kimi_split_validation.py \
  --device cuda --threads 4 --output components.jsonl
printf 'RUNNING_PROFILE\n' > coordinator-status
bash scripts/kimi_split_profile_job.sh
printf 'RUNNING_SHORT_MODEL\n' > coordinator-status
timeout --signal=TERM --kill-after=15s 600s "$KIMI_PYTHON" -u bench/kimi_split_validation.py \
  --device cuda --threads 4 --model-dir "$KIMI_MODEL_DIR" \
  --prompt-tokens 512 --teacher-tokens 4 --output short-model.jsonl
sha256sum -c source.sha256 > source-verification.txt
printf 'COMPLETE\n' > coordinator-status
