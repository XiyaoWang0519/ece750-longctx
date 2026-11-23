#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
# A redelivered queue entry must not overwrite a finished or running attempt.
if [ -e job.status ]; then
  exit 0
fi
trap 'echo "EXIT $?" > job.status' EXIT
echo RUNNING > job.status
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
python=/home/group1/ece750-kimi-capacity/.venv/bin/python
model=/home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551
corpus=/home/group1/ece750-kimi-capacity/data/war_and_peace.txt
resume=/dev/shm/group1-kimi-fair-split-512k-r2.OVqdKRzD/prefix/train-524288.pt
n=1048544
sha256sum -c source.sha256 > source-check.txt
echo "337617b5c185e9de8ac993c840a6cfc9a512d9d62fb7618695921ac5f7ebb785  $resume" | sha256sum -c - > resume-check.txt
nvidia-smi > gpu.txt
lscpu > cpu.txt
KIMI_TEST_CUDA=1 timeout --signal=TERM --kill-after=30s 300s "$python" -m unittest -v \
  tests.test_kimi_split tests.test_kimi_split_concurrent \
  tests.test_kimi_prefetch tests.test_kimi_cpu_attention tests.test_kimi_two_ended > cuda-tests.txt 2>&1
# These limits sum below the queue's two-hour task limit.
timeout --signal=TERM --kill-after=30s 4200s "$python" -m bench.kimi_expanded_capture \
  --model-dir "$model" --corpus "$corpus" --artifacts prefix --output capture.jsonl --name train \
  --lengths "$n" --steps 16 --prefill flash_tiled --resume "$resume" > capture.txt 2>&1
timeout --signal=TERM --kill-after=30s 2400s "$python" -m bench.kimi_overhead_probe \
  --case-set merge_long --repeats 12 --model-dir "$model" --prefix "prefix/train-$n.pt" \
  --output measure.jsonl > measure.txt 2>&1
# The raw record is complete here; a summary error can be fixed and rerun offline.
"$python" -m analysis.kimi_merge_probe measure.jsonl --output summary.json > summary.txt 2>&1 \
  || echo "summary failed" > summary.failed
