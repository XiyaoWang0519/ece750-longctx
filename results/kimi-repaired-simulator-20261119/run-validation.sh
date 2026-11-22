#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$(dirname "$0")"
trap 'echo "EXIT $?" > job.status' EXIT
echo RUNNING > job.status
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
python=/home/group1/ece750-kimi-capacity/.venv/bin/python
model=/home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551
corpus=/home/group1/ece750-kimi-capacity/data/war_and_peace.txt
sha256sum -c source.sha256 > source-check.txt
nvidia-smi > gpu.txt
lscpu > cpu.txt
mapfile -t lengths < targets.txt
(( ${#lengths[@]} >= 1 && ${#lengths[@]} <= 3 ))
for length in "${lengths[@]}"; do
    [[ "$length" =~ ^[0-9]+$ ]]
    ((length > 32768 && length <= 262144 && length != 131072))
done
"$python" -m bench.kimi_expanded_capture --model-dir "$model" --corpus "$corpus" \
  --artifacts prefix --output capture.jsonl --name fresh --offset 1550000 \
  --lengths "${lengths[@]}" --steps 16 --prefill flash_tiled > capture.txt 2>&1
for length in "${lengths[@]}"; do
    "$python" -m bench.kimi_expanded_measure --model-dir "$model" \
        --prefix "prefix/fresh-$length.pt" --configs "configs-$length.json" \
        --output "measure-$length.jsonl" --dataset holdout --predictor validation-seal.json \
        --threads 6 --steps 16 --repeats 6 --index-format bf16_exact > "measure-$length.txt" 2>&1
    "$python" extract-tokens.py "prefix/fresh-$length.pt"
done
