#!/bin/bash
# Experiment 10: when total spend reaches DRAIN_AT, stop both pods from starting new questions (A bound 0, B bound
# 1000) so questions already in flight finish instead of being lost at the hard cap. Each pod then writes DONE and
# its watcher terminates it; the watchers' cap (cap file - 0.03) still applies if draining runs long.
DRAIN_AT=${1:-3.66}; START_BAL=4.4803889197
R=$(cd "$(dirname "$0")/../.." && pwd)/results/runpod_gen
KEY="-o ConnectTimeout=20 -i $HOME/.ssh/id_ed25519"
while true; do
  bal=$(timeout 60 runpodctl user 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["clientBalance"])' 2>/dev/null)
  if [ -n "$bal" ] && python3 -c "import sys; sys.exit(0 if $START_BAL - $bal >= $DRAIN_AT else 1)"; then
    pkill -f balance.py
    timeout 60 ssh $KEY -p 11301 root@99.69.17.69 'echo 0 > /workspace/exp10/out/bound'; a=$?
    timeout 60 ssh $KEY -p 11343 root@64.119.209.250 'echo 1000 > /workspace/exp10/out/bound'; b=$?
    echo "$(date -u +%FT%TZ) spent \$$(python3 -c "print(round($START_BAL - $bal, 3))"): draining, no new questions (A ssh $a, B ssh $b)" | tee -a "$R/drain.log"
    [ $a -eq 0 ] && [ $b -eq 0 ] && exit 0
  fi
  sleep 60
done
