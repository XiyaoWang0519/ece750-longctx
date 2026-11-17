#!/usr/bin/env bash
set -eu
umask 077
trap 'echo "EXIT $?" > job.status' EXIT
echo RUNNING > job.status
export PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
sha256sum -c source.sha256 > source-check.txt
nvidia-smi --query-gpu=name,uuid,driver_version --format=csv > gpu.csv
/home/group1/ece750-kimi-capacity/.venv/bin/python -u diagnose.py > replay.jsonl 2> replay.stderr
