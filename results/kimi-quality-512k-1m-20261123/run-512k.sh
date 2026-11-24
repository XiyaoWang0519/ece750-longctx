#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
if [ -e job-512k.status ]; then exit 0; fi
trap 'echo "EXIT $?" > job-512k.status' EXIT
echo RUNNING > job-512k.status
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
export KIMI_NATIVE_DIR="$PWD/native" CC=gcc
python=/home/group1/ece750-kimi-capacity/.venv/bin/python
model=/home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551
text=/home/group1/ece750-kimi-capacity/data/war_and_peace.txt
nvidia-smi > gpu.txt
lscpu > cpu.txt
KIMI_TEST_CUDA=1 timeout --signal=TERM --kill-after=30s 360s "$python" -m unittest -v \
  tests.test_kimi_native tests.test_kimi_split tests.test_kimi_split_concurrent \
  tests.test_kimi_two_ended tests.test_kimi_split_quality tests.test_kimi_long_quality > cuda-tests.txt 2>&1
timeout --signal=TERM --kill-after=30s 600s "$python" -m bench.kimi_long_quality --stage smoke \
  --model-dir "$model" --text "$text" --output smoke.jsonl > smoke.txt 2>&1
status=0
timeout --signal=TERM --kill-after=30s 5700s "$python" -m bench.kimi_long_quality --stage 512k \
  --model-dir "$model" --text "$text" --checkpoint checkpoint-512k.pt --output quality-512k.jsonl \
  > quality-512k.txt 2>&1 || status=$?
"$python" -m analysis.kimi_long_quality quality-512k.jsonl --output summary-512k.json > summary-512k.txt 2>&1 \
  || echo "summary failed" > summary-512k.failed
exit "$status"
