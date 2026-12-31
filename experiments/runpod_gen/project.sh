#!/bin/bash
# Print Experiment 10 progress and a cost/time projection for the remaining questions.
O=/home/tejad/Projects/EQwen/results/runpod_gen/exp10-podA
python3 - "$O" <<'PY'
import json, sys, glob, gzip, time, subprocess
O = sys.argv[1]
st = json.load(open(O + '/raw/status.json'))
bal = json.loads(subprocess.run(['runpodctl', 'user'], capture_output=True, text=True).stdout)['clientBalance']
spent = 4.4803889197 - bal
done = st['done_total']; tok = st['tokens']; tps = st['tok_s']
qtok = []
for p in glob.glob(O + '/raw/part-*.jsonl.gz'):
    for l in gzip.open(p, 'rt'):
        r = json.loads(l); qtok.append(sum(s['reasoning_tokens'] + s['answer_tokens'] for s in r['samples']))
mq = sum(qtok) / max(len(qtok), 1)
left = 1000 - done
hrs = left * mq / tps / 3600
corr = 0; nres = 0
for g in glob.glob(O + '/graded/*/grades.jsonl'):
    corr += sum(json.loads(l)['grade']['correct'] for l in open(g))
for g in glob.glob(O + '/graded/*/index.json'):
    nres += len(json.load(open(g)))
print(f"{time.strftime('%H:%M', time.gmtime())} UTC: {done} questions done, {left} left; {tps:.0f} tok/s; {mq:.0f} tokens/question "
      f"(n={len(qtok)}); spent ${spent:.3f}; projected {hrs:.1f} h more, total ${spent + hrs * 0.22:.2f}; "
      f"graded correct {corr}, residuals {nres}")
PY
