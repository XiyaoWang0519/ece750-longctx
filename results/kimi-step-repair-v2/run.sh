#!/usr/bin/env bash
set -eu -o pipefail
umask 077
root=$(cd "$(dirname "$0")" && pwd)
stage=$1
case "$stage" in train-a|train-b|holdout-a|holdout-b) ;; *) exit 2 ;; esac
cd "$root/$stage"
trap 'echo "EXIT $?" > job.status' EXIT
echo RUNNING > job.status
export PYTHONPATH="$root" PYTHONDONTWRITEBYTECODE=1 OMP_WAIT_POLICY=PASSIVE OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export TMPDIR="$PWD" HF_MODULES_CACHE="$PWD/hf" TRITON_CACHE_DIR="$PWD/triton" TORCHINDUCTOR_CACHE_DIR="$PWD/inductor"
python=/home/group1/ece750-kimi-capacity/.venv/bin/python
model=/home/group1/ece750-kimi-capacity/models/kimi-linear-bf16-e1df551
(cd "$root" && sha256sum -c source.sha256) > source-check.txt
dataset=${stage%-*}
part=${stage#*-}
corpus=/home/group1/ece750-kimi-capacity/data/war_and_peace.txt
seal=()
if [[ "$dataset" == holdout ]]; then
    corpus="$root/holdout.txt"
    (cd "$root" && sha256sum -c candidate.sha256)
    seal=(--predictor "$root/candidate.json")
fi
prefix="$root/$dataset-prefix/$dataset-1048544.pt"
if [[ "$part" == a ]]; then
    "$python" -m bench.kimi_expanded_capture --model-dir "$model" --corpus "$corpus" \
      --artifacts "$root/$dataset-prefix" --output capture.jsonl --name "$dataset" --lengths 1048544 --steps 32 --prefill flash_tiled
    parts=(a1)
else
    test -s "$prefix"
    parts=(b1 b2)
fi
for batch in "${parts[@]}"; do
    "$python" -m bench.kimi_expanded_measure --model-dir "$model" --prefix "$prefix" --configs "$root/$batch.json" \
      --output "$batch.jsonl" --dataset "$dataset" "${seal[@]}" --threads "${batch:1}" --steps 32 --repeats 6 --index-format bf16_exact
done
case "$stage" in
 train-b)
    "$python" "$root/step_costs.py" freeze
    (cd "$root" && sha256sum candidate.json > candidate.sha256)
    ;;
 holdout-b)
    "$python" "$root/step_costs.py" score
    ;;
esac
