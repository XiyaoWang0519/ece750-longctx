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
export KIMI_NATIVE_DIR="$PWD/native" CC=gcc
python=/home/group1/ece750-kimi-capacity/.venv/bin/python
model=/home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551
prefix512=/dev/shm/group1-kimi-fair-split-512k-r2.OVqdKRzD/prefix/train-524288.pt
prefix1m=/dev/shm/group1-kimi-async-merge-1m.cSwlIyDW/prefix/train-1048544.pt
sha256sum -c source.sha256 > source-check.txt
echo "337617b5c185e9de8ac993c840a6cfc9a512d9d62fb7618695921ac5f7ebb785  $prefix512" | sha256sum -c - > prefix-512k-check.txt
nvidia-smi > gpu.txt
lscpu > cpu.txt
gcc --version > compiler.txt
KIMI_TEST_CUDA=1 timeout --signal=TERM --kill-after=30s 360s "$python" -m unittest -v \
  tests.test_kimi_native tests.test_kimi_split tests.test_kimi_split_concurrent \
  tests.test_kimi_prefetch tests.test_kimi_cpu_attention tests.test_kimi_two_ended > cuda-tests.txt 2>&1
{ date -u +%FT%TZ; uptime; ps -eo user:12,pcpu,etimes,comm --sort=-pcpu | head -12; } > load-before.txt 2>&1
timeout --signal=TERM --kill-after=30s 1500s "$python" -m bench.kimi_overhead_probe \
  --case-set fine10_optimized --repeats 12 --profile-rounds 4 --model-dir "$model" --prefix "$prefix512" \
  --output measure-512k.jsonl > measure-512k.txt 2>&1
# The raw record is complete here; a summary error can be fixed and rerun offline.
"$python" -m analysis.kimi_merge_probe measure-512k.jsonl --output summary-512k.json > summary-512k.txt 2>&1 \
  || echo "summary failed" > summary-512k.failed
{ date -u +%FT%TZ; uptime; ps -eo user:12,pcpu,etimes,comm --sort=-pcpu | head -12; } > load-between.txt 2>&1
if [ ! -s "$prefix1m" ]; then
  echo "missing $prefix1m" > prefix-1m-missing.txt
  exit 0
fi
sha256sum "$prefix1m" > prefix-1m-sha256.txt
timeout --signal=TERM --kill-after=30s 2400s "$python" -m bench.kimi_overhead_probe \
  --case-set fine10_optimized --repeats 12 --profile-rounds 4 --model-dir "$model" --prefix "$prefix1m" \
  --output measure-1m.jsonl > measure-1m.txt 2>&1
{ date -u +%FT%TZ; uptime; ps -eo user:12,pcpu,etimes,comm --sort=-pcpu | head -12; } > load-after.txt 2>&1
"$python" -m analysis.kimi_merge_probe measure-1m.jsonl --output summary-1m.json > summary-1m.txt 2>&1 \
  || echo "summary failed" > summary-1m.failed
