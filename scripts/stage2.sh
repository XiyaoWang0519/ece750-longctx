#!/usr/bin/env bash
# 2B / 32K paired Stage 2 evaluation. Run on an idle CUDA server with the existing environment.
set -euo pipefail
cd "$(dirname "$0")/.."
ENV_DIR=${ECE750_ENV:-$HOME/ece750-venv}
[ "$ENV_DIR" = none ] || source "$ENV_DIR/bin/activate"
MODEL=${MODEL:-Qwen/Qwen3.5-2B}
CONTEXT=${CONTEXT:-32768}
N=${N:-25}
BUDGETS=${BUDGETS:-"0.01 0.05 0.10"}
REPEATS=${REPEATS:-3}
STEPS=${STEPS:-"speed accuracy"}
mkdir -p results/logs
nvidia-smi --query-gpu=name,memory.used,utilization.gpu --format=csv
# Avoid launching experiments on a GPU already in use.
active_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader)
if [[ "$active_pids" =~ [0-9] ]]; then
  echo 'GPU has active compute processes; retry when idle.' >&2
  exit 1
fi
state() { printf '%s %s\n' "$(date -u +%FT%TZ)" "$1" > results/stage2.status; }
state GPU_PREFLIGHT
python tests/test_baselines.py
python tests/test_retrieval.py
python bench/check_gdn.py
python - <<'PY'
import json
from pathlib import Path
rows = [json.loads(line) for line in Path("results/results.jsonl").read_text().splitlines()]
assert rows[-1].get("fused_gdn"), "fused GDN preflight failed; do not compare timings with the old fused baselines"
PY
python tests/test_retrieval_cuda.py
bash data/get_text.sh
run() {
  local label=$1; shift
  timeout "${TIMEOUT:-120m}" "$@" 2>&1 | tee "results/logs/stage2-${label}-$(date +%Y%m%d-%H%M%S).log"
}
if [[ " $STEPS " == *" accuracy "* ]]; then
  # Generate ONCE, so every method sees the same prompts. Existing sample files are reused.
  for task in niah_multikey qa; do
    if [ ! -f "accuracy/data/${MODEL//\//__}/${task}_${CONTEXT}.jsonl" ]; then
      run "gen-$task" python accuracy/ruler_lite.py gen --model "$MODEL" --lengths "$CONTEXT" --tasks "$task" --n "$N" --seed 0
    fi
  done
fi
if [[ " $STEPS " == *" accuracy "* ]]; then
  state ACCURACY_PREFLIGHT
  for method in dense cluster cluster_centroid; do
    ECE750_RESULTS=results/preflight-results.jsonl run "preflight-$method" python accuracy/ruler_lite.py eval --model "$MODEL" --lengths "$CONTEXT" --tasks niah_multikey qa --limit 1 --method "$method" --budget 0.05
  done
fi
state PREFLIGHT_PASSED
printf '%s\n' "$(date -u +%FT%TZ)" > results/preflight.passed
state EVALUATING
if [[ " $STEPS " == *" speed "* ]]; then
  for ((rep=1; rep<=REPEATS; rep++)); do
    for method in b1 b2 b3; do
      run "speed-$method-$rep" python bench/run_decode.py --model "$MODEL" --context "$CONTEXT" --method "$method"
    done
    for budget in $BUDGETS; do
      for method in cluster cluster_centroid; do
        run "speed-$method-$budget-$rep" python bench/run_decode.py --model "$MODEL" --context "$CONTEXT" --method "$method" --budget "$budget"
      done
    done
  done
fi
if [[ " $STEPS " == *" accuracy "* ]]; then
  for method in dense b2 b3; do
    run "accuracy-$method" python accuracy/ruler_lite.py eval --model "$MODEL" --lengths "$CONTEXT" --tasks niah_multikey qa --limit "$N" --method "$method"
  done
  for budget in $BUDGETS; do
    for method in cluster cluster_centroid; do
      run "accuracy-$method-$budget" python accuracy/ruler_lite.py eval --model "$MODEL" --lengths "$CONTEXT" --tasks niah_multikey qa --limit "$N" --method "$method" --budget "$budget"
    done
  done
fi
python scripts/summarize.py
