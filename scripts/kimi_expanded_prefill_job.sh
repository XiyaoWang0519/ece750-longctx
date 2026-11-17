#!/usr/bin/env bash
set -euo pipefail
cd "${KIMI_RUN_DIR:?}"
: "${KIMI_PREFIX:?}" "${KIMI_TOKENS:?}"
export PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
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
"$KIMI_PYTHON" -m unittest tests.test_kimi_expanded_prefill tests.test_kimi_expanded_prefill_simulator > tests.log 2>&1
KIMI_EXTRA=()
KIMI_PREFIXES=("$KIMI_PREFIX")
if [ -n "${KIMI_PREFIX_2:-}" ]; then KIMI_PREFIXES+=("$KIMI_PREFIX_2"); fi
if [ "${KIMI_EMPTY:-0}" = 1 ]; then KIMI_EXTRA+=(--include-empty); fi
if [ "${KIMI_DATASET:-train}" = train ] && [ -n "${KIMI_TRAIN_QUERIES:-}" ]; then
    read -r -a KIMI_QUERY_LIST <<< "$KIMI_TRAIN_QUERIES"
    KIMI_EXTRA+=(--queries "${KIMI_QUERY_LIST[@]}")
fi
if [ "${KIMI_DATASET:-train}" = holdout ]; then KIMI_EXTRA+=(--predictor "${KIMI_PREDICTOR:?}" --queries 32 33 96 192 255 256 257 384 480 511 512); fi
timeout --signal=TERM --kill-after=30s 7200s "$KIMI_PYTHON" -u bench/kimi_expanded_prefill.py --model-dir /home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551 --prefix "${KIMI_PREFIXES[@]}" --tokens "$KIMI_TOKENS" --index-format "${KIMI_INDEX_FORMAT:-bf16_exact}" --dataset "${KIMI_DATASET:-train}" "${KIMI_EXTRA[@]}" --output prefill.jsonl
sha256sum -c source.sha256 > source-check-after.txt
nvidia-smi -q > gpu-after.txt
printf 'COMPLETE\n' > status
