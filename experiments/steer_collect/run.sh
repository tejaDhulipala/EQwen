#!/bin/bash
# Launch Experiment 9 collection: temperature meter + collector, restarting either if it dies.
# Usage: run.sh OUT     Stop: touch OUT/STOP (finish in-flight questions) or OUT/STOP_NOW
cd "$(dirname "$0")/../.." || exit 1
OUT=$1; mkdir -p "$OUT/meter"
PY=.work/venv/bin/python
meter() { [ -e "$OUT/meter/temp.csv" ] && mv "$OUT/meter" "$OUT/meter-$(date +%Y%m%dT%H%M%S)" && mkdir -p "$OUT/meter"; $PY -u experiments/overnight/meter.py "$OUT/meter" >> "$OUT/meter.log" 2>&1 & echo $! > "$OUT/meter.pid"; }
meter
fails=0
while true; do
  $PY -u experiments/steer_collect/collect.py "$OUT" >> "$OUT/collect.out" 2>&1 &
  CP=$!; echo $CP > "$OUT/collect.pid"
  while kill -0 $CP 2>/dev/null; do
    kill -0 "$(cat "$OUT/meter.pid")" 2>/dev/null || { echo "$(date '+%F %T') meter died, restarting" >> "$OUT/run.log"; meter; }
    sleep 10
  done
  wait $CP; code=$?
  echo "$(date '+%F %T') collector exit $code" >> "$OUT/run.log"
  if [ $code -eq 0 ] || [ $code -eq 4 ]; then break; fi
  fails=$((fails+1)); [ $fails -ge 5 ] && { echo "$(date '+%F %T') giving up after $fails crashes" >> "$OUT/run.log"; break; }
  sleep 30
done
touch "$OUT/meter/stop"
echo "$(date '+%F %T') run.sh done" >> "$OUT/run.log"
