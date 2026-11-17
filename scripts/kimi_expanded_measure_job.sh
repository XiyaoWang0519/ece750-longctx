#!/usr/bin/env bash
set -euo pipefail
cd "${KIMI_RUN_DIR:?}"
: "${KIMI_THREADS:?}" "${KIMI_CONFIGS:?}" "${KIMI_PREFIX:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS="$KIMI_THREADS" MKL_NUM_THREADS="$KIMI_THREADS" OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
KIMI_TELEMETRY_PID=
trap 'code=$?; if [ -n "$KIMI_TELEMETRY_PID" ]; then kill "$KIMI_TELEMETRY_PID" 2>/dev/null || true; fi; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > status; fi' EXIT
printf 'RUNNING\n' > status
sha256sum -c source.sha256 > source-check.txt
nvidia-smi -q > gpu-before.txt
lscpu > cpu.txt
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv -l 1 > telemetry.csv &
KIMI_TELEMETRY_PID=$!
KIMI_PYTHON=/home/group1/ece750-kimi-capacity/.venv/bin/python
env KIMI_TEST_CUDA=1 "$KIMI_PYTHON" -m unittest tests.test_kimi_prefetch tests.test_kimi_expanded_capture tests.test_kimi_expanded_measure tests.test_kimi_split_concurrent > tests.log 2>&1
KIMI_EXTRA=()
KIMI_PREFIXES=("$KIMI_PREFIX")
if [ -n "${KIMI_PREFIX_2:-}" ]; then KIMI_PREFIXES+=("$KIMI_PREFIX_2"); fi
if [ "${KIMI_DATASET:-train}" = holdout ]; then KIMI_EXTRA+=(--predictor "${KIMI_PREDICTOR:?}"); fi
timeout --signal=TERM --kill-after=30s "${KIMI_TIMEOUT_SECONDS:-14400}s" "$KIMI_PYTHON" -u bench/kimi_expanded_measure.py --model-dir /home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551 --prefix "${KIMI_PREFIXES[@]}" --configs "$KIMI_CONFIGS" --threads "$KIMI_THREADS" --steps "${KIMI_STEPS:-16}" --index-format "${KIMI_INDEX_FORMAT:-bf16_exact}" --dataset "${KIMI_DATASET:-train}" "${KIMI_EXTRA[@]}" --output measure.jsonl
sha256sum -c source.sha256 > source-check-after.txt
nvidia-smi -q > gpu-after.txt
printf 'COMPLETE\n' > status
