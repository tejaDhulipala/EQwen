"""Experiment 10: move the split point between pod A (ascending from 0) and pod B (descending from 999) so both
finish together. Reads the status.json files the watchers copy, estimates each pod's tokens/s over the last
30 minutes, and writes the new bound to both pods. The bound is clamped to stay MARGIN questions away from what
either pod has already fed, so no question is fed twice or skipped, and it is frozen once fewer than FREEZE
questions remain unfed between the two frontiers or either pod has finished.

Usage: python balance.py <podA_out> <hostA> <portA> <podB_out> <hostB> <portB>
"""
import json, subprocess, sys, time
from pathlib import Path

MARGIN, FREEZE, EVERY, WINDOW = 12, 40, 300, 1800
oa, ha, pa, ob, hb, pb = sys.argv[1:7]
pods = dict(A=(Path(oa), ha, pa), B=(Path(ob), hb, pb))
hist = dict(A=[], B=[])


def log(msg):
    line = time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()) + ' ' + msg
    print(line, flush=True)
    with open(Path(oa).parent / 'balance.log', 'a') as f:
        f.write(line + '\n')


def ssh(host, port, cmd):
    return subprocess.run(['ssh', '-o', 'ConnectTimeout=20', '-i', str(Path.home() / '.ssh/id_ed25519'), '-p', port,
                           f'root@{host}', cmd], capture_output=True, text=True, timeout=60)


def rate(h):
    if len(h) < 2:
        return None
    t1, k1 = h[-1]
    old = [x for x in h if x[0] >= t1 - WINDOW]
    t0, k0 = old[0]
    return (k1 - k0) / (t1 - t0) if t1 > t0 else None


while True:
    st = {}
    for k, (o, _, _) in pods.items():
        try:
            st[k] = json.loads((o / 'raw' / 'status.json').read_text())
        except Exception:
            st[k] = None
        if st[k]:
            if not hist[k] or hist[k][-1][0] != st[k]['t']:
                hist[k].append((st[k]['t'], st[k]['tokens']))
    if any((o / 'raw' / 'DONE').exists() for o, _, _ in pods.values()):
        log('a pod finished; bound frozen; exiting')
        break
    if st['A'] and st['B'] and st['B']['fed_last'] is not None:
        fa = st['A']['fed_last'] + 1          # next question A would feed
        fb = st['B']['fed_last']              # lowest question B has fed
        ra, rb = rate(hist['A']), rate(hist['B'])
        cur = st['A']['bound']
        if fb - fa < FREEZE:
            log(f'frontiers A {fa} B {fb}: frozen at {cur}; exiting')
            break
        if ra and rb:
            new = int(round(fa + (fb - fa) * ra / (ra + rb)))
            new = max(fa + MARGIN, min(fb - MARGIN, new))
            if new != cur:
                # Write order makes a failed second write leave an overlap (duplicate work), never a gap:
                # raising the bound goes to A first, lowering it goes to B first.
                order = [('A', ha, pa), ('B', hb, pb)] if new > cur else [('B', hb, pb), ('A', ha, pa)]
                ok = {}
                for name, h, p in order:
                    ok[name] = ssh(h, p, f'echo {new} > /workspace/exp10/out/bound').returncode == 0
                    if not ok[name]:
                        break
                oka, okb = ok.get('A'), ok.get('B')
                log(f'A next {fa} at {ra:.0f} tok/s, B lowest {fb} at {rb:.0f} tok/s: bound {cur} -> {new} '
                    f'(written A {oka} B {okb})')
            else:
                log(f'A next {fa} at {ra:.0f} tok/s, B lowest {fb} at {rb:.0f} tok/s: bound stays {cur}')
        else:
            log(f'waiting for rates; A next {fa}, B lowest {fb}, bound {cur}')
    time.sleep(EVERY)
