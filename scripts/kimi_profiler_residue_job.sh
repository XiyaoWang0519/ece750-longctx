#!/usr/bin/env bash
set -euo pipefail
: "${KIMI_RUN_DIR:?}" "${KIMI_ARTIFACT_DIR:?}"
cd "$KIMI_RUN_DIR"
sha256sum -c source.sha256 > source-check.txt
export PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
KIMI_PYTHON=/home/group1/ece750-kimi-capacity/.venv/bin/python
KIMI_TELEMETRY_PID=
trap 'code=$?; if [ -n "$KIMI_TELEMETRY_PID" ]; then kill "$KIMI_TELEMETRY_PID" 2>/dev/null || true; fi; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > status; fi' EXIT
printf 'RUNNING\n' > status
nvidia-smi -q > gpu-before.txt
lscpu > cpu.txt
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv -l 1 > telemetry.csv &
KIMI_TELEMETRY_PID=$!
for KIMI_INTERVENTION in profiler sham; do
  timeout --signal=TERM --kill-after=15s 1200s "$KIMI_PYTHON" -u bench/kimi_profiler_residue.py --intervention "$KIMI_INTERVENTION" --artifacts "$KIMI_ARTIFACT_DIR" --output "$KIMI_INTERVENTION.jsonl"
done
nvidia-smi -q > gpu-after.txt
sha256sum -c source.sha256 > source-check-after.txt
printf 'COMPLETE\n' > status
