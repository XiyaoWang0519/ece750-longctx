#!/usr/bin/env bash
set -euo pipefail
: "${KIMI_RUN_DIR:?}" "${KIMI_PYTHON:?}" "${KIMI_MODEL_DIR:?}"
cd "$KIMI_RUN_DIR"
sha256sum -c source.sha256 > source-check.txt
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
KIMI_TELEMETRY_PID=
trap 'code=$?; if [ -n "$KIMI_TELEMETRY_PID" ]; then kill "$KIMI_TELEMETRY_PID" 2>/dev/null || true; fi; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > status; fi' EXIT
printf 'TESTS\n' > status
nvidia-smi -q > gpu-before.txt
lscpu > cpu.txt
nvidia-smi --query-gpu=timestamp,temperature.gpu,power.draw,clocks.sm,clocks.mem,utilization.gpu,memory.used --format=csv -l 1 > telemetry.csv &
KIMI_TELEMETRY_PID=$!
"$KIMI_PYTHON" -m pip freeze > environment.txt
env KIMI_TEST_CUDA=1 "$KIMI_PYTHON" -m unittest discover -s tests -p 'test_kimi*.py' > tests.log 2>&1
for run in a b; do
  seed=11; if [ "$run" = b ]; then seed=29; fi
  printf 'BASE_%s\n' "$run" > status
  timeout --signal=TERM --kill-after=15s 1800s "$KIMI_PYTHON" -u bench/kimi_sim_profile.py --suite base --output base-$run.jsonl --order-seed "$seed" --max-seconds 1700
 done
printf 'HOLDOUT\n' > status
timeout --signal=TERM --kill-after=15s 900s "$KIMI_PYTHON" -u bench/kimi_sim_profile.py --suite holdout --output holdout.jsonl --seed 1750 --order-seed 41 --max-seconds 850
printf 'RESIDENT_MODEL\n' > status
timeout --signal=TERM --kill-after=15s 1500s "$KIMI_PYTHON" -u bench/kimi_sim_profile.py --suite resident --output resident.jsonl --order-seed 53 --model-dir "$KIMI_MODEL_DIR" --max-seconds 1400
nvidia-smi -q > gpu-after.txt
sha256sum -c source.sha256 > source-check-after.txt
printf 'COMPLETE\n' > status
