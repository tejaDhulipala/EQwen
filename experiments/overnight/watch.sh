#!/bin/zsh
# Wait until something worth looking at happens in an overnight run, then print a summary and exit.
# Usage: watch.sh OUT [MAX_MINUTES]. Exits on: a new fault/result/decision/cooling/skip/STOP line,
# the supervisor process ending, or MAX_MINUTES (default 60) passing.
OUT=$1; MAX=${2:-60}
EVENTS='fault|result|decision|cooling|SKIPPED|STOPPING|PREFLIGHT|abandon|limit reached|supervisor exit'
count() { cat $OUT/supervisor.log $OUT/worker.log $OUT/collect.log 2>/dev/null | grep -cE "$EVENTS"; }
base=$(count); start=$(date +%s); why=timer
while (( $(date +%s) - start < MAX * 60 )); do
  sleep 30
  if (( $(count) > base )); then why=event; break; fi
  if ! pgrep -f "overnight.py $OUT" >/dev/null; then why=supervisor-gone; break; fi
done
echo "WAKE: $why at $(date)"
echo "--- supervisor"; tail -5 $OUT/supervisor.log
echo "--- events"; cat $OUT/supervisor.log $OUT/worker.log $OUT/collect.log 2>/dev/null | grep -E "$EVENTS" | tail -8
echo "--- worker"; tail -4 $OUT/worker.log 2>/dev/null
echo "--- collect"; tail -3 $OUT/collect.log 2>/dev/null
echo "--- records"; for a in bf16 q4 q8 q4kv8; do echo "$a $(ls $OUT/records/$a 2>/dev/null | wc -l)"; done; echo "part5 $(ls -d $OUT/part5/[0-9]* 2>/dev/null | wc -l)"
echo "--- temp now"; tail -1 $(cat $OUT/current_meter)/temp.csv
echo "--- disk/swap"; df -h / | tail -1; sysctl -n vm.swapusage
