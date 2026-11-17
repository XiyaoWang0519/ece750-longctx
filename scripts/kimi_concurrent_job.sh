#!/usr/bin/env bash
set -euo pipefail
: "${KIMI_RUN_DIR:?}" "${KIMI_MODE:?}" "${KIMI_ARTIFACT_DIR:?}"
cd "$KIMI_RUN_DIR"
sha256sum -c source.sha256 > source-check.txt
export PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
KIMI_PYTHON=/home/group1/ece750-kimi-capacity/.venv/bin/python
KIMI_TELEMETRY_PID=
trap 'code=$?; if [ -n "$KIMI_TELEMETRY_PID" ]; then kill "$KIMI_TELEMETRY_PID" 2>/dev/null || true; fi; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > status; fi' EXIT
printf 'RUNNING %s\n' "$KIMI_MODE" > status
nvidia-smi -q > gpu-before.txt
lscpu > cpu.txt
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv -l 1 > telemetry.csv &
KIMI_TELEMETRY_PID=$!
env KIMI_TEST_CUDA=1 "$KIMI_PYTHON" -m unittest tests.test_kimi_split_concurrent tests.test_kimi_cpu_attention tests.test_kimi_sim_frozen > tests.log 2>&1
KIMI_EXTRA=()
if [ "$KIMI_MODE" = validate ]; then KIMI_EXTRA+=(--predictor "$KIMI_PREDICTOR"); fi
if [ "$KIMI_MODE" = smoke ]; then KIMI_EXTRA+=(--repeats 1); fi
timeout --signal=TERM --kill-after=15s 5000s "$KIMI_PYTHON" -u bench/kimi_concurrent.py --mode "$KIMI_MODE" --output "$KIMI_MODE.jsonl" --artifacts "$KIMI_ARTIFACT_DIR" --model-dir /home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551 --corpus /home/group1/ece750-kimi-capacity/data/war_and_peace.txt "${KIMI_EXTRA[@]}"
nvidia-smi -q > gpu-after.txt
sha256sum -c source.sha256 > source-check-after.txt
printf 'COMPLETE\n' > status
