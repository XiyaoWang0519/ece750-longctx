#!/usr/bin/env bash
# Run on the jump host after staging the frozen source and keeping the SSH socket open.
set -eu -o pipefail
umask 077
cd "$HOME/ece750-diagnostics/step-repair-v2"
exec 9>coordinator.lock
flock -n 9
scratch=$(cat scratch)
[[ "$scratch" =~ ^/dev/shm/kimi-step-repair\.[a-zA-Z0-9]{8}$ ]]
remote=(ssh -S "/tmp/kimi-step-repair-$(id -u)-v2" -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$PWD/hostkey" group1@ece-nebula20.eng.uwaterloo.ca)
queue_python=/opt/gpu-queue/venv/bin/python3
# The v1 coordinator manages its own job and evidence. Wait without polling.
"${remote[@]}" "$queue_python - 2f57c09c-406b-4aac-b5a9-2b6282127f19" <<'PY'
import sys
sys.path.insert(0, '/opt/gpu-queue')
from tasks import run_gpu_job
job = run_gpu_job.AsyncResult(sys.argv[1])
job.get(propagate=False)
if job.state != 'SUCCESS':
    raise RuntimeError('Inspect the preceding GPU job before starting fresh captures')
PY
for stage in train-a train-b holdout-a holdout-b; do
    mkdir -p "$stage"
    if ! test -f "$stage/verified"; then
        if ! test -f "$stage/receipt"; then
            (set -C; date -u > "$stage/intent")
            "${remote[@]}" -n "set -eu -o pipefail; cd '$scratch/$stage'; gpu-submit timeout -k 5s 6890s bash ../run.sh '$stage' | tee submission.txt" > "$stage/receipt.partial"
            mv "$stage/receipt.partial" "$stage/receipt"
        fi
        task=$(sed -n 's/^Task ID *: *\([0-9a-f-]*\)$/\1/p' "$stage/receipt")
        [[ "$task" =~ ^[0-9a-f-]{36}$ ]]
        "${remote[@]}" "$queue_python - '$scratch' '$stage' '$task'" < collect.py > "$stage/evidence.partial.tgz"
        tar -tzf "$stage/evidence.partial.tgz" > "$stage/members"
        mv "$stage/evidence.partial.tgz" "$stage/evidence.tgz"
        mkdir -p "$stage/received"
        tar -xzf "$stage/evidence.tgz" -C "$stage/received"
        (cd "$stage/received" && sha256sum -c results.sha256) > "$stage/archive-check"
        grep -qx 'EXIT 0' "$stage/received/job.status"
        grep -qx SUCCESS "$stage/received/scheduler.state"
        touch "$stage/verified"
    fi
    if [[ "$stage" == *-b ]]; then
        dataset=${stage%-*}
        "${remote[@]}" -n "cd '$scratch' && rm -f -- '$dataset-prefix/$dataset-1048544.pt' '$dataset-a/$dataset-1048544-t1-logits.pt' '$dataset-b/$dataset-1048544-t1-logits.pt' '$dataset-b/$dataset-1048544-t2-logits.pt'"
    fi
done
python3 publish_result.py
touch collection-complete
ssh -S "/tmp/kimi-step-repair-$(id -u)-v2" -O exit group1@ece-nebula20.eng.uwaterloo.ca
