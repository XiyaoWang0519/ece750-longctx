#!/usr/bin/env bash
set -euo pipefail
: "${KIMI_RUN_DIR:?}" "${KIMI_PYTHON:?}" "${KIMI_MODEL_DIR:?}" "${KIMI_PROOF_MODE:?}"
cd "$KIMI_RUN_DIR"
sha256sum -c source.sha256 > source-check.txt
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
KIMI_TELEMETRY_PID=
trap 'code=$?; if [ -n "$KIMI_TELEMETRY_PID" ]; then kill "$KIMI_TELEMETRY_PID" 2>/dev/null || true; fi; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > status; fi' EXIT
printf 'RUNNING %s\n' "$KIMI_PROOF_MODE" > status
nvidia-smi -q > gpu-before.txt
lscpu > cpu.txt
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv -l 1 > telemetry.csv &
KIMI_TELEMETRY_PID=$!
if [ "$KIMI_PROOF_MODE" = capture ]; then
  env KIMI_TEST_CUDA=1 "$KIMI_PYTHON" -m unittest tests.test_kimi_cpu_attention tests.test_kimi_split tests.test_kimi_sim_frozen > tests.log 2>&1
fi
timeout --signal=TERM --kill-after=15s 1600s "$KIMI_PYTHON" -u bench/kimi_sim_frozen.py --mode "$KIMI_PROOF_MODE" --output "$KIMI_PROOF_MODE.jsonl" --artifacts "$KIMI_ARTIFACT_DIR" --model-dir "$KIMI_MODEL_DIR" --corpus /home/group1/ece750-kimi-capacity/data/war_and_peace.txt --envelope "${KIMI_ENVELOPE:-short}"
nvidia-smi -q > gpu-after.txt
sha256sum -c source.sha256 > source-check-after.txt
printf 'COMPLETE\n' > status
