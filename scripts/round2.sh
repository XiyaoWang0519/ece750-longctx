#!/usr/bin/env bash
# Server round 2 on eceubuntu2, after round1.sh: 9B 4-bit, RULER dense accuracy, k-means coverage.
#   bash scripts/round2.sh
#   STEPS="ruler" bash scripts/round2.sh
# Same conventions as round1.sh (env in $ECE750_ENV, timeouts, logs in results/logs/).
set -uo pipefail
cd "$(dirname "$0")/.."
ENV_DIR=${ECE750_ENV:-$HOME/ece750-venv}
STEPS=${STEPS:-"9b ruler_gen ruler cov"}
MODEL_9B=${MODEL_9B:-Qwen/Qwen3.5-9B}
RULER_N=${RULER_N:-25}
mkdir -p results/logs
nvidia-smi --query-gpu=name,memory.used,memory.total,utilization.gpu --format=csv
[ "$ENV_DIR" != none ] && source "$ENV_DIR/bin/activate"

step() {
  local name=$1 t=$2; shift 2
  [[ " $STEPS " == *" $name "* ]] || return 0
  echo "== $name: $* ($(date +%T)) =="
  timeout "$t" "$@" 2>&1 | tee "results/logs/$name.$(date +%m%d-%H%M%S).log" | tail -25
  echo "-- $name exit ${PIPESTATUS[0]}"
}
bash data/get_text.sh >/dev/null

# 9B: NF4 first. OOMs are recorded, not fatal. If NF4 does not load at all, try a GPTQ checkpoint with
# MODEL_9B=<gptq repo> (needs `pip install gptqmodel`), then Qwen/Qwen3.5-4B.
step 9b 60m python bench/run_decode.py --model "$MODEL_9B" --quant nf4 --context 8192 32768 65536 --method b1
step 9b 60m python bench/run_decode.py --model "$MODEL_9B" --quant nf4 --context 65536 131072 --method b2

# RULER dense accuracy, both models at 8K-32K (Qwen3-1.7B supports 32K natively)
for M in Qwen/Qwen3-1.7B Qwen/Qwen3.5-2B; do
  step ruler_gen 20m python accuracy/ruler_lite.py gen  --model "$M" --lengths 8192 16384 32768 --n "$RULER_N"
  step ruler     120m python accuracy/ruler_lite.py eval --model "$M" --lengths 8192 16384 32768
done

# k-means coverage at 32K (dump ~ 6 layers x 2 heads x 32K x 256 x fp16 = 200 MB)
step cov 30m python analysis/kmeans_coverage.py dump --context 32768
step cov 60m python analysis/kmeans_coverage.py analyze --dump results/dumps/kv_32768.pt

python scripts/summarize.py
