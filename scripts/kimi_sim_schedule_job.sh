#!/usr/bin/env bash
set -euo pipefail
: "${KIMI_RUN_DIR:?}" "${KIMI_PYTHON:?}"
cd "$KIMI_RUN_DIR"
sha256sum -c source.sha256 > source-check.txt
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
KIMI_TELEMETRY_PID=
trap 'code=$?; if [ -n "$KIMI_TELEMETRY_PID" ]; then kill "$KIMI_TELEMETRY_PID" 2>/dev/null || true; fi; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > status; fi' EXIT
nvidia-smi -q > gpu-before.txt
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv -l 1 > telemetry.csv &
KIMI_TELEMETRY_PID=$!
for repeat in 0 1; do
  for mode in default passive shortgil passive-shortgil single; do
    threads=4; gil=5000; unset OMP_WAIT_POLICY
    case "$mode" in
      passive) export OMP_WAIT_POLICY=PASSIVE;;
      shortgil) gil=100;;
      passive-shortgil) export OMP_WAIT_POLICY=PASSIVE; gil=100;;
      single) threads=1;;
    esac
    export OMP_NUM_THREADS="$threads" MKL_NUM_THREADS="$threads"
    printf 'RUNNING %s %s\n' "$mode" "$repeat" > status
    timeout --signal=TERM --kill-after=10s 360s "$KIMI_PYTHON" -u bench/kimi_sim_schedule.py --output "$mode-$repeat.jsonl" --threads "$threads" --gil-us "$gil" --repeat-id "$repeat"
  done
done
nvidia-smi -q > gpu-after.txt
sha256sum -c source.sha256 > source-check-after.txt
printf 'COMPLETE\n' > status
