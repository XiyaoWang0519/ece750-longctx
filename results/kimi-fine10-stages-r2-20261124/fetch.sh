#!/bin/bash
# Wait for the probe, then copy results without caches and verify SHA-256.
# Read-only for the queue: it never cancels the job or stops the keeper.
set -u
S=/dev/shm/group1-kimi-fine10-stages-r2.cv9co22b
O=/Users/xiyaowang/Developer/Projects/ece750-longctx/results/kimi-fine10-stages-r2-20261124
KEY=/Users/xiyaowang/.ssh/id_ed25519_uwaterloo_ece621
LOG="$O/fetch.log"
POLL=120
# Keeper PID 121581 (sleep 518400) preserves /dev/shm well past this deadline.
DEADLINE=$(date -j -u -f '%Y-%m-%dT%H:%M:%SZ' 2026-11-25T06:00:00Z +%s)

remote() {
  ssh -T -o BatchMode=yes -o ConnectTimeout=20 -o ServerAliveInterval=15 -o ServerAliveCountMax=4 \
    -o StrictHostKeyChecking=yes -o IdentitiesOnly=yes -o ControlMaster=no -o ControlPath=none \
    -o ProxyCommand="ssh -o BatchMode=yes -o ConnectTimeout=20 -o ControlMaster=no -o ControlPath=none -W %h:%p eceterm2.uwaterloo.ca" \
    -i "$KEY" group1@ece-nebula20.eng.uwaterloo.ca "$@"
}
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }

while :; do
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then say "WATCH_TIMEOUT"; exit 3; fi
  if st=$(remote "if [ ! -d $S ]; then echo SCRATCH_MISSING; else cat $S/job.status 2>/dev/null || echo QUEUED; fi"); then
    say "status=$st"
    case "$st" in
      EXIT*) break ;;
      SCRATCH_MISSING) exit 4 ;;
    esac
  else
    say "connection_failed"
  fi
  sleep "$POLL"
done

mkdir "$O/result" || { say "RESULT_DIRECTORY_EXISTS"; exit 6; }
for attempt in 1 2 3 4 5; do
  if remote "set -e; cd $S; find . -type f ! -path './prefix/*' ! -path './hf/*' ! -path './triton/*' ! -path './inductor/*' ! -path './data-gym-cache/*' ! -path '*/__pycache__/*' ! -name result.sha256 -print0 | sort -z | xargs -0 sha256sum > result.sha256; tar -czf - --exclude=./prefix --exclude=./hf --exclude=./triton --exclude=./inductor --exclude=./data-gym-cache --exclude=__pycache__ ." \
    | tar -xzf - -C "$O/result" \
    && (cd "$O/result" && shasum -a 256 -c result.sha256 > ../fetch-verify.txt 2>&1); then
    say "FETCH_VERIFIED files=$(wc -l < "$O/result/result.sha256") job_status=$st"
    exit 0
  fi
  say "fetch_attempt_failed=$attempt"
  sleep 60
done
say "FETCH_FAILED"
exit 5
