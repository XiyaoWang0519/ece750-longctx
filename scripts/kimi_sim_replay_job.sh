#!/usr/bin/env bash
set -euo pipefail
: "${KIMI_RUN_DIR:?}" "${KIMI_PYTHON:?}" "${KIMI_ARTIFACT_DIR:?}" "${KIMI_DATASET:?}"
cd "$KIMI_RUN_DIR"
sha256sum -c source.sha256 > source-check.txt
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
trap 'code=$?; if [ "$code" -ne 0 ]; then printf "FAILED exit=%s\n" "$code" > status; fi' EXIT
printf 'RUNNING %s\n' "$KIMI_DATASET" > status
nvidia-smi -q > gpu-before.txt
KIMI_REPLAY_EXTRA=()
if [ "${KIMI_ISOLATE_POOLS:-0}" = 1 ]; then KIMI_REPLAY_EXTRA+=(--isolate-pools); fi
if [ "${KIMI_DERIVED_CALIBRATION:-0}" = 1 ]; then KIMI_REPLAY_EXTRA+=(--derived-calibration); fi
timeout --signal=TERM --kill-after=10s 600s "$KIMI_PYTHON" -u bench/kimi_sim_replay.py --artifacts "$KIMI_ARTIFACT_DIR" --output replay.jsonl --dataset "$KIMI_DATASET" --seed "${KIMI_ORDER_SEED:-6601}" --gil-us "${KIMI_GIL_US:-5000}" --expected-artifacts "${KIMI_EXPECTED_ARTIFACTS:-32}" --order "${KIMI_REPLAY_ORDER:-interleaved}" "${KIMI_REPLAY_EXTRA[@]}"
nvidia-smi -q > gpu-after.txt
sha256sum -c source.sha256 > source-check-after.txt
printf 'COMPLETE\n' > status
