#!/bin/bash
# Wait for the RunPod job, then copy its results and verify SHA-256. Never deletes the pod.
set -u
O=/Users/xiyaowang/Developer/Projects/ece750-longctx/results/kimi-fine10-optimized-runpod-20261124
POD=/private/tmp/claude-501/-Users-xiyaowang--claude-spares-spare-CHdhjt/57e6ab1f-e434-408d-a753-c50f6ffe03e1/scratchpad/runpod/pod.sh
LOG="$O/fetch.log"
say() { echo "$(date -u +%FT%TZ) $*" | tee -a "$LOG"; }
DEADLINE=$(date -j -u -f '%Y-%m-%dT%H:%M:%SZ' 2026-11-25T06:25:00Z +%s)
while :; do
  if [ "$(date +%s)" -ge "$DEADLINE" ]; then say WATCH_TIMEOUT; exit 3; fi
  s=$("$POD" 'cat /root/run/job.status' 2>/dev/null) || { say connection_failed; sleep 60; continue; }
  say "status=$s"
  case "$s" in EXIT*) break;; esac
  sleep 120
done
mkdir -p "$O/result"
"$POD" 'cd /root/run && rm -rf hf triton inductor native/*.o 2>/dev/null; find . -type f ! -name result.sha256 -print0 | sort -z | xargs -0 sha256sum > result.sha256 && tar czf - .' | tar xzf - -C "$O/result" || { say copy_failed; exit 4; }
(cd "$O/result" && shasum -a 256 -c result.sha256 > /dev/null) && say "COPIED_OK $s" || { say checksum_failed; exit 5; }
