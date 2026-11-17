#!/usr/bin/env bash
set -euo pipefail
umask 077
cd "$HOME/ece750-diagnostics/step23-30-r2"
exec 9>coordinator.lock
flock -n 9
scratch=$(cat scratch)
[[ "$scratch" =~ ^/dev/shm/group1-kimi-step23-retry2\.[a-zA-Z0-9]{8}$ ]]
sock="/tmp/kimi23-mux-$(id -u)-r2"
remote=(ssh -T -S "$sock" -o BatchMode=yes -o StrictHostKeyChecking=yes -o UserKnownHostsFile="$PWD/hostkey" group1@ece-nebula20.eng.uwaterloo.ca)
# An exclusive intent survives disconnects and prevents ambiguous resubmission.
if ! test -f submission.txt; then
    (set -o noclobber; date -u > submission.intent)
    "${remote[@]}" -n "cd '$scratch' && (umask 077; set -o pipefail; test -f hold-1048544.pt && test -f preflight.OK && gpu-submit timeout -k 10s 1800s bash run.sh | tee submission.txt)" > submission.partial
    mv submission.partial submission.txt
fi
task=$(sed -n 's/^Task ID *: *\([0-9a-f-]*\)$/\1/p' submission.txt)
[[ "$task" =~ ^[0-9a-f-]{36}$ ]]
"${remote[@]}" "/opt/gpu-queue/venv/bin/python3 - '$scratch' '$task'" < collect_replay.py > evidence.partial.tgz
tar -tzf evidence.partial.tgz > members.txt
mv evidence.partial.tgz evidence.tgz
mkdir -p received
tar -xzf evidence.tgz -C received
(cd received && sha256sum -c results.sha256) > archive-check.txt
if grep -qx 'EXIT 0' received/job.status && grep -q '"state": "SUCCESS"' received/scheduler.json; then
    cp summarize.py received/
    python3 received/summarize.py > summary.log
    touch verified
fi
# The jump host holds the verified raw evidence before the RAM copy is released.
"${remote[@]}" -n "cd '$scratch' && rm -f -- hold-1048544.pt"
ssh -S "$sock" -O exit group1@ece-nebula20.eng.uwaterloo.ca
