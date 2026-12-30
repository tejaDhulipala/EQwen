"""Unscored checks for steer.py: hash, hook equivalence against a reference forward, batch invariance
of per-answer draws, and decode throughput by batch size and context. Run: test_steer.py [sweep]"""
import sys, time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import steer  # noqa: E402  (patches mlx-lm)
import mlx.core as mx  # noqa: E402
from mlx_lm.models.cache import KVCache  # noqa: E402
from common import Model  # noqa: E402


class R:
    def __init__(self, seed):
        self.seed, self.draws, self.prev, self.curr, self.prompt_ref = seed, 0, None, None, None
        self.ids, self.uid, self.lane, self.plen = [], None, None, 0

    def length(self):
        return self.plen + len(self.ids)


def np_uniform(seed, count, V):
    M = 0xFFFFFFFF
    i = np.arange(V, dtype=np.uint64)
    x = ((seed * steer.M1) & M) ^ ((count * steer.M2) & M) ^ ((i * steer.M3) & M)
    x ^= x >> 16; x = (x * 0x7FEB352D) & M
    x ^= x >> 15; x = (x * 0x846CA68B) & M
    x ^= x >> 16
    return ((x >> 8).astype(np.float64) + 0.5) / (1 << 24)


def run(lane, rows, prompts, n):
    for r, p in zip(rows, prompts):
        r.plen = len(p)
        lane.add(r, p)
    while min(len(r.ids) for r in rows) < n:
        for resp in lane.step():
            lane.w.rows[resp.uid].ids.append(resp.token)
    return rows


def main():
    u = np.array(steer.uniform(mx.array([12345, 7]), mx.array([3, 0]), 1000))
    ref = np.stack([np_uniform(12345, 3, 1000), np_uniform(7, 0, 1000)])
    print('hash matches numpy:', np.abs(u - ref).max() < 1e-6, 'mean', u.mean().round(3), 'min', u.min(), 'max', u.max())

    m = Model('q8')
    model = m._model
    qs = ['What is $2+3$?', 'Find the remainder when $2^{100}$ is divided by $7$.',
          'How many positive divisors does $360$ have?', 'Solve for $x$: $3x+5=20$.']
    prompts = [m.prompt(q)[2] for q in qs]

    # 1. one answer through the lane, then teacher-force the same tokens through a plain KVCache forward
    lane = steer.Lane('t', model, 8)
    row = run(lane, [R(111)], prompts[1:2], 64)[0]
    hooked = []
    lane2 = steer.Lane('t2', model, 8)
    r2 = R(111); r2.plen = len(prompts[1]); lane2.add(r2, prompts[1])
    while len(r2.ids) < 64:
        for resp in lane2.step():
            r2.ids.append(resp.token)
            hooked.append(np.array(r2.prev[0][r2.prev[1]].astype(mx.float32)))
    print('same tokens on rerun (alone):', row.ids[:64] == r2.ids[:64])
    w = lane2.w
    cache = [KVCache() for _ in model.layers]
    toks = prompts[1] + r2.ids
    w(mx.array([toks[:len(prompts[1]) - 1]]), cache)
    refs = []
    for t in toks[len(prompts[1]) - 1:len(prompts[1]) - 1 + 64]:
        logits = w(mx.array([[t]]), cache)
        refs.append(np.array(w.captured[0].astype(mx.float32)))
    # hooked[k] = states of the token fed just before response token k = toks[plen-1+k]
    d = [np.abs(a - b).max() / (np.abs(b).max() + 1e-6) for a, b in zip(hooked, refs)]
    print('hook vs reference forward, relative max diff: first', round(float(d[0]), 5), 'max', round(float(max(d)), 5))
    pref = np.array(r2.prompt_ref[0][r2.prompt_ref[1]].astype(mx.float32))
    print('prompt-token resid equals first reference step:', np.abs(pref - refs[0]).max() / np.abs(refs[0]).max())

    # 2. batch invariance: answer 111 alone vs in a ragged batch of 4
    lane3 = steer.Lane('t3', model, 8)
    rows = run(lane3, [R(5), R(111), R(9), R(77)], [prompts[0], prompts[1], prompts[2], prompts[3]], 64)
    a, b = row.ids[:64], rows[1].ids[:64]
    first = next((k for k in range(64) if a[k] != b[k]), None)
    print('answer 111 alone vs batch of 4: identical first 64 tokens:', a == b, 'first divergence at', first)

    if 'sweep' in sys.argv:
        sweep(m, model, prompts)


def sweep(m, model, prompts):
    """Decode tokens/s by batch size B at context length L (pure decode after prefill)."""
    base = prompts[1]
    for L in (1024, 4096, 12000):
        for B in (1, 4, 8, 16, 24, 32):
            if B * L > 120_000:
                continue
            lane = steer.Lane('s', model, B)
            filler = (base * (L // len(base) + 1))[:L]
            rows = [R(1000 + j) for j in range(B)]
            for r in rows:
                r.plen = L
                lane.add(r, filler)
            while min(len(r.ids) for r in rows) < 4:
                for resp in lane.step():
                    lane.w.rows[resp.uid].ids.append(resp.token)
            mx.synchronize()
            t0, n = time.perf_counter(), 0
            while n < 64:
                lane.step(); n += 1
            mx.synchronize()
            dt = time.perf_counter() - t0
            print(f'L {L:6d} B {B:3d}: {B * n / dt:7.0f} tok/s  ({1000 * dt / n:5.1f} ms/step)  peak {mx.get_peak_memory() / 1e9:.1f} GB', flush=True)
            for r in list(lane.rows):
                lane.drop(r)
            del lane
            mx.clear_cache(); mx.reset_peak_memory()


if __name__ == '__main__':
    main()
