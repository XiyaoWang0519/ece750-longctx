#!/usr/bin/env bash
set -euo pipefail
: "${KIMI_RUN_DIR:?}" "${KIMI_PYTHON:?}"
cd "$KIMI_RUN_DIR"
sha256sum -c source.sha256 > source-check.txt
export PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
trap 'code=$?; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > status; fi' EXIT
nvidia-smi -q > gpu-before.txt
# ABBA order separates the intervention from simple time/temperature drift.
for item in default-0 passive-0 passive-1 default-1; do
  unset OMP_WAIT_POLICY
  case "$item" in passive-*) export OMP_WAIT_POLICY=PASSIVE;; esac
  repeat="${item##*-}"
  if [ "$repeat" = 0 ]; then orders='interleaved blocked'; else orders='blocked interleaved'; fi
  for order in $orders; do
    printf 'RUNNING %s %s\n' "$item" "$order" > status
    timeout --signal=TERM --kill-after=10s 180s "$KIMI_PYTHON" -u bench/kimi_sim_schedule.py --output "$item-$order.jsonl" --repeat-id "$repeat" --cases diagnostic --order "$order" --repeats 200
  done
done
nvidia-smi -q > gpu-after.txt
sha256sum -c source.sha256 > source-check-after.txt
printf 'COMPLETE\n' > status
