#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [ -e job-1m.status ]; then exit 0; fi
trap 'echo "EXIT $?" > job-1m.status' EXIT
echo RUNNING > job-1m.status
[ -s checkpoint-512k.pt ] || { echo "missing 512K checkpoint" > quality-1m.txt; exit 3; }
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
export KIMI_NATIVE_DIR="$PWD/native" CC=gcc
python=/home/group1/ece750-kimi-capacity/.venv/bin/python
model=/home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551
text=/home/group1/ece750-kimi-capacity/data/war_and_peace.txt
status=0
timeout --signal=TERM --kill-after=30s 6600s "$python" -m bench.kimi_long_quality --stage 1m \
  --model-dir "$model" --text "$text" --checkpoint checkpoint-512k.pt --output quality-1m.jsonl \
  > quality-1m.txt 2>&1 || status=$?
"$python" -m analysis.kimi_long_quality quality-1m.jsonl --output summary-1m.json > summary-1m.txt 2>&1 \
  || echo "summary failed" > summary-1m.failed
exit "$status"
