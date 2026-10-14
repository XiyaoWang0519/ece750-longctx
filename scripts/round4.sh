#!/usr/bin/env bash
# Server round 4 on eceubuntu2: k-means coverage variants on the round-2 dump (2B, 32K), no model needed.
#   bash scripts/round4.sh
# Variants: Euclidean vs spherical (cosine) k-means, more Lloyd iterations, and always keeping the first
# 4 keys (sinks) + last 64 keys (recent window) inside the same budget. Cluster size 16 was best in round 2.
set -uo pipefail
cd "$(dirname "$0")/.."
ENV_DIR=${ECE750_ENV:-$HOME/ece750-venv}
DUMP=${DUMP:-results/dumps/kv_32768.pt}
mkdir -p results/logs
[ "$ENV_DIR" != none ] && source "$ENV_DIR/bin/activate"
[ -f "$DUMP" ] || timeout 30m python analysis/kmeans_coverage.py dump --context 32768

run() {
  echo "== coverage $* ($(date +%T)) =="
  timeout 60m python analysis/kmeans_coverage.py analyze --dump "$DUMP" --cluster-size 16 "$@" \
    > "results/logs/coverage.$(date +%m%d-%H%M%S).log" 2>&1
  echo "-- exit $?"
}
for metric in l2 cos; do
  for iters in 10 30; do
    run --metric "$metric" --iters "$iters"
    run --metric "$metric" --iters "$iters" --sink 4 --recent 64
  done
done
python scripts/summarize.py
