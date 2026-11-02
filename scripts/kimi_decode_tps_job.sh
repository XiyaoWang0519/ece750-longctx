#!/usr/bin/env bash
# Submit the frozen snapshot through gpu-submit; never attach to the active run.
set -euo pipefail
task_repo="$(cd "$(dirname "$0")/.." && pwd)"
: "${KIMI_PYTHON:?Set the checked CUDA Python executable}"
: "${KIMI_AFTER_RUN:?Set the original capacity validation run directory}"
cd "$task_repo"
sha256sum -c snapshot.sha256
"$KIMI_PYTHON" - "$KIMI_AFTER_RUN" <<'PY'
import json
from pathlib import Path
import sys

run = Path(sys.argv[1])
if not (run / 'status').exists() or (run / 'status').read_text().strip() != 'COMPLETE':
    raise SystemExit('TPS task not started: original capacity run did not complete successfully; inspect it first')
events = [json.loads(line) for line in (run / 'events.jsonl').read_text().splitlines()]
completed = [event for event in events if event['event'] == 'probe_complete']
if len(completed) != 1 or completed[0].get('real_checkpoint_1M_pass') is not True:
    raise SystemExit('TPS task not started: original validation has no real-checkpoint 1M pass')
print(f'Original 1M capacity run passed: {run}', flush=True)
PY
export KIMI_RUNS_DIR="$task_repo/results/decode-tps"
exec bash "$task_repo/scripts/kimi_capacity_job.sh" \
  --sdpa-math --measure-decode --decode-steps 80 --decode-warmup 16 \
  --lengths 32768,131072,524288,1048576 "$@"
