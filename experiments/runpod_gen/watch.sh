#!/bin/bash
# Experiment 10 laptop watcher: copy finished parts from the pod, grade/extract them, and enforce the spend cap.
# Usage: watch.sh <pod_id> <ssh_host> <ssh_port> <local_out> <start_balance>
# Spend cap (USD) and hard wall-clock deadline (unix s) are read every loop from <local_out>/cap and
# <local_out>/deadline, so they can be changed while it runs. Terminates the pod when the job writes DONE,
# when spend reaches cap - 0.03, or at the deadline, after a final copy.
POD=$1; HOST=$2; PORT=$3; OUT=$4; START_BAL=$5
REPO=$(cd "$(dirname "$0")/../.." && pwd)
PY=$REPO/.work/gen/venv/bin/python
RSH="ssh -o StrictHostKeyChecking=accept-new -o ConnectTimeout=20 -o ServerAliveInterval=30 -i $HOME/.ssh/id_ed25519 -p $PORT"
SSH="$RSH root@$HOST"
mkdir -p "$OUT/raw" "$OUT/graded"
log() { echo "$(date -u +%FT%TZ) $*" | tee -a "$OUT/watch.log"; }

sync() {
  timeout 300 rsync -a --partial -e "$RSH" --exclude '*.tmp' "root@$HOST:/workspace/exp10/out/" "$OUT/raw/" 2>>"$OUT/watch.err" \
    || timeout 300 scp -q -P "$PORT" -i "$HOME/.ssh/id_ed25519" "root@$HOST:/workspace/exp10/out/{part-*.jsonl.gz,manifest.json,DONE}" "$OUT/raw/" 2>>"$OUT/watch.err"
  timeout 60 $SSH 'tail -1 /workspace/exp10/gen.log' > "$OUT/last_gen_line" 2>/dev/null
}

extract() {  # in the background, one at a time, so it never delays copying or the spend checks
  (flock -n 9 || exit 0; "$PY" "$REPO/experiments/runpod_gen/grade_extract.py" --src "$OUT/raw" --dst "$OUT/graded" >> "$OUT/extract.log" 2>&1) 9>"$OUT/extract.lock" &
}

finish() {
  log "finishing: $1"
  for k in 1 2 3; do sync && break; sleep 10; done
  n=$(ls "$OUT"/raw/part-*.jsonl.gz 2>/dev/null | wc -l)
  log "local parts: $n; terminating pod $POD"
  for k in 1 2 3 4 5; do
    runpodctl pod remove "$POD" >> "$OUT/watch.log" 2>&1 && break
    sleep 20
  done
  # Also terminate every other Experiment 10 pod, so one watcher's cap stops all spending.
  for other in $(runpodctl pod list 2>/dev/null | python3 -c 'import json,sys
for p in json.load(sys.stdin):
    if p.get("name","").startswith("eqwen-exp10"): print(p["id"])' 2>/dev/null); do
    log "terminating other pod $other"; runpodctl pod remove "$other" >> "$OUT/watch.log" 2>&1
  done
  runpodctl pod list >> "$OUT/watch.log" 2>&1
  log "POD_TERMINATED"
  extract; wait
  log "WATCH_EXIT"
  exit 0
}

last_extract=0
while true; do
  CAP=$(cat "$OUT/cap"); DEADLINE=$(cat "$OUT/deadline")
  bal=$(timeout 60 runpodctl user 2>/dev/null | python3 -c 'import json,sys; print(json.load(sys.stdin)["clientBalance"])' 2>/dev/null)
  spent=$(python3 -c "print(round($START_BAL - ${bal:-$START_BAL}, 4))")
  now=$(date +%s)
  sync
  log "spent \$$spent of \$$CAP; $(ls "$OUT"/raw/part-*.jsonl.gz 2>/dev/null | wc -l) parts; pod: $(cat "$OUT/last_gen_line" 2>/dev/null)"
  # A failed balance read must not skip the cap check: three failures in a row (about 6 minutes) stop the pod.
  if [ -z "$bal" ]; then fails=$((fails + 1)); log "balance read failed ($fails in a row)"; else fails=0; fi
  if [ "${fails:-0}" -ge 3 ]; then finish "balance unreadable"; fi
  if [ -n "$bal" ] && python3 -c "import sys; sys.exit(0 if $spent >= $CAP - 0.03 else 1)"; then finish "spend cap"; fi
  if [ "$now" -ge "$DEADLINE" ]; then finish "deadline"; fi
  if [ -f "$OUT/raw/DONE" ]; then finish "job wrote DONE ($(cat "$OUT/raw/DONE"))"; fi
  if [ $((now - last_extract)) -ge 600 ]; then extract; last_extract=$now; fi
  sleep 120
done
