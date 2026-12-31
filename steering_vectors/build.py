"""Rebuild qwen3-0.6b_within_question_long_minus_short.npy and pairs.json from the graded RunPod residuals.

Per question with >= 2 correct answers: residual (29 x 1024, last thinking token) of the longest correct answer
minus that of the shortest (by reasoning tokens, ties broken by sample index); the vector is the mean over questions.
Run from the repo root: python steering_vectors/build.py [results/runpod_gen/20261231T0900Z]
"""
import collections, glob, json, sys
from pathlib import Path

import numpy as np

base = sys.argv[1] if len(sys.argv) > 1 else 'results/runpod_gen/20261231T0900Z'
out = Path(__file__).resolve().parent

recs = {}
for p in sorted(glob.glob(base + '/exp10-pod*/graded/part-*')):
    g = {(r['n'], r['i']): r for r in map(json.loads, open(p + '/grades.jsonl'))}
    for row, (n, i) in enumerate(json.load(open(p + '/index.json'))):
        r = g[(n, i)]
        assert r['grade']['correct']
        assert (r['id'], i) not in recs
        recs[(r['id'], i)] = (r['reasoning_tokens'], i, p, row)

byq = collections.defaultdict(list)
for (q, _), v in recs.items():
    byq[q].append(v)

mm = {}
def resid(p, row):
    if p not in mm:
        mm[p] = np.load(p + '/resid_final.npy', mmap_mode='r')
    return np.asarray(mm[p][row], dtype=np.float64)

total, pairs = np.zeros((29, 1024)), []
for q, c in sorted(byq.items()):
    if len(c) < 2:
        continue
    c.sort(key=lambda t: (t[0], t[1]))
    lo, hi = c[0], c[-1]
    if lo[0] == hi[0]:
        continue
    total += resid(hi[2], hi[3]) - resid(lo[2], lo[3])
    pairs.append(dict(id=q, long_i=hi[1], long_tokens=hi[0], short_i=lo[1], short_tokens=lo[0]))

v = (total / len(pairs)).astype(np.float32)
np.save(out / 'qwen3-0.6b_within_question_long_minus_short.npy', v)
json.dump(pairs, open(out / 'pairs.json', 'w'))
print(f'{len(pairs)} questions, vector {v.shape}')
