"""Steering-data collection (Experiment 9). MATH train Levels 2, 3, 4, rotating one question at a time
(L2, L3, L4, L2, ...), each level in a fixed random order without replacement. 8 answers per question from
8-bit-weight Qwen3-0.6B (BF16 KV), thinking mode, temperature 0.6, top-p 0.95, top-k 20, per-answer
counter-based random draws. Reasoning is uncapped up to 32,768 tokens total; answers after </think> are
capped at 2,048 tokens. Saved per answer: residual stream (embedding + 28 blocks) at the final reasoning
token (the token fed just before </think> was sampled) and at the last prompt token, text, grade, timings.

Scheduling. Continuous batching with three mlx-lm BatchGenerators by current length (BatchKVCache pads
every row to the longest, so mixing lengths wastes memory and bandwidth): A < 2,048 tokens (up to 8 rows),
B 2,048-8,192 (up to 4), C >= 8,192 (up to 2). Rows move between lanes with their cache. If the padded
cache would not fit measured memory (MLX active memory under ACTIVE_LIMIT, system free memory plus MLX
buffer cache above FREE_ADMIT), rows wait; if free memory falls below FREE_PARK, rows are parked (cache
dropped) and later re-prefilled from their tokens. Parking and moving replay the discarded pending draw, so each answer's draws stay fixed.

Run: collect.py OUT [--smoke]   Stop: touch OUT/STOP (between questions) or OUT/STOP_NOW.
"""
import json, os, shutil, subprocess, sys, time
from hashlib import sha256
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import steer  # noqa: E402
import mlx.core as mx  # noqa: E402
from common import CLOSE, EOS, ROOT, SAMPLE, Model, atomic_json, grade, sha, thermal_limited  # noqa: E402

out = Path(sys.argv[1])
SMOKE = '--smoke' in sys.argv
ROWS = 8
CONTEXT = 32768 if not SMOKE else 2600
ANSWER_CAP = 2048
LANES = [('A', 0, 8), ('B', 2048, 6), ('C', 8192, 3)] if not SMOKE else [('A', 0, 8), ('B', 600, 4), ('C', 1500, 2)]
BUDGET = 80_000 if not SMOKE else int(os.environ.get('SMOKE_BUDGET', 9000))   # hard cap on padded cache tokens
KVB = 114_688                  # BF16 KV bytes per token (28 layers x 8 heads x 128 x 2 x 2)
ACTIVE_LIMIT = 9.5e9 if not SMOKE else float(os.environ.get('SMOKE_ACTIVE', 9.5e9))          # MLX active memory ceiling (Metal recommended working set is 11.45 GB)
FREE_ADMIT = 1.5e9             # system free + MLX buffer cache must stay above this after admitting a row
FREE_PARK = 0.75e9             # park a row when it falls below this
A_GROWTH = 512                 # lane A rows reserve their length plus this, not the lane ceiling
SLACK = 3000 if not SMOKE else 600   # admission headroom, so a re-admitted row is not parked again at once
MAX_Q = 16                # questions in flight
HOT_C, RESUME_C, SUSTAIN_S = 97.0, 80.0, 10   # pause only if the hottest sensor stays >= HOT_C for SUSTAIN_S
# seconds (user: brief spikes are fine) or macOS reports a thermal limit   # 1 Hz sensor readings overshoot the trigger by up to ~10 C; user cap is 95 C
# override at run time with OUT/thermal.json {"hot": .., "resume": .., "sustain": ..}
TRAIN = ROOT / '.work/math_train/train.jsonl'
TRAIN_SHA = 'c6428771c7eaf1b33ad0446f7f3ecb68929b0764b32823368b99891f00a2fbb4'
LEVELS = ['Level 2', 'Level 3', 'Level 4']
SOURCES = ['collect.py', 'steer.py']


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with (out / 'collect.log').open('a') as f:
        f.write(line + '\n')


def hottest():
    try:
        p = out / 'meter' / 'temp.csv'
        if time.time() - p.stat().st_mtime > 15:      # stale: meter not writing
            return None
        with p.open('rb') as f:
            f.seek(max(0, p.stat().st_size - 300))
            return float(f.read().decode().strip().split('\n')[-1].split(',')[2])
    except Exception:
        return None


def order():
    assert sha(TRAIN) == TRAIN_SHA, 'training set hash mismatch'
    rows = [json.loads(x) for x in TRAIN.read_text().splitlines()]
    by = {L: sorted([r for r in rows if r['level'] == L and r['answer']],
                    key=lambda r: sha256(f"eqwen-steer-v1|42|{r['id']}".encode()).hexdigest()) for L in LEVELS}
    n = min(len(v) for v in by.values())
    return [by[L][k] for k in range(n) for L in LEVELS]


class Row:
    def __init__(self, q, i):
        self.q, self.i = q, i
        self.seed = int(sha256(f"eqwen-steer-decode-v1|42|{q.item['id']}|{i}".encode()).hexdigest()[:8], 16)
        self.draws, self.ids, self.phase, self.finish = 0, [], 'reasoning', None
        self.prev = self.curr = self.prompt_ref = None
        self.prompt_resid = self.final_resid = None
        self.final_kind, self.reasoning_len = None, None
        self.uid, self.lane, self.parks, self.moves, self.started = None, None, 0, 0, False
        self.pending = False       # a sampled token is waiting in the generator (one draw ahead)
        self.times = {}

    def length(self):
        return len(self.q.prompt) + len(self.ids)


class Question:
    def __init__(self, n, item, prompt):
        self.n, self.item, self.prompt = n, item, prompt
        self.rows = [Row(self, i) for i in range(ROWS)]
        self.t0 = time.time()


def res(ref):
    st, i = ref
    return np.array(st[i].astype(mx.float32))


class Collector:
    def __init__(self):
        self.m = Model('q8')
        mx.set_cache_limit(2 * 1024 ** 3)
        self.lanes = [steer.Lane(name, self.m._model, cap) for name, _, cap in LANES]
        self.lo = {name: lo for name, lo, _ in LANES}
        self.cap = {name: cap for name, _, cap in LANES}
        self.waiting = []          # rows not in any lane: unstarted or parked, oldest question first
        self.inflight = []
        self.items = order()
        self.next_n = 0
        self.tokens = 0
        self.stats = dict(parks=0, moves=0, cool_s=0.0)
        self._free, self._free_t, self._since_park = 0, 0.0, 99

    def lane_for(self, length):
        name = [n for n, lo, _ in LANES if length >= lo][-1]
        return next(l for l in self.lanes if l.name == name)

    def total(self):
        return sum(l.usage() for l in self.lanes)

    def projected(self, lane, length):
        """Padded total if a row of this length joined lane, reserving lane A growth to its ceiling."""
        t = 0
        for l in self.lanes:
            rows = l.rows + ([None] if l is lane else [])
            if not rows:
                continue
            longest = max([r.length() for r in l.rows] + ([length] if l is lane else []))
            if l.name == 'A':
                longest = min(longest + A_GROWTH, self.lo['B'])
            t += len(rows) * longest
        return t

    def rollback(self, r):
        """The row's pending sampled token is discarded on removal: replay that draw next time."""
        if r.pending:
            r.draws -= 1
            r.curr = r.prev
            r.pending = False

    def park(self, r):
        r.lane.drop(r)
        self.rollback(r)
        r.parks += 1
        self.stats['parks'] += 1
        self.waiting.append(r)

    def move(self, r, dest):
        cache, _ = r.lane.drop(r, keep_cache=True)
        for c in cache:
            c.trim(1)              # re-feed the last token so the discarded draw is replayed
        self.rollback(r)
        r.moves += 1
        self.stats['moves'] += 1
        dest.add(r, [r.ids[-1]], cache)

    def admit(self):
        """Start waiting rows where they fit; open a new question whenever lane A has a free slot that no
        waiting row can use (rows left in flight are often all long, which would leave lane A idle)."""
        self.admit_existing()
        A = self.lanes[0]
        while (len(A.rows) < self.cap['A'] and len(self.inflight) < MAX_Q and self.next_n < len(self.items)
               and not any(self.lane_for(r.length()) is A for r in self.waiting)):
            n = self.next_n
            self.next_n += 1
            if (out / 'q' / f'{n:05d}').exists():
                continue
            item = self.items[n]
            q = Question(n, item, self.m.prompt(item['problem'])[2])
            self.inflight.append(q)
            self.waiting.extend(q.rows)
            before = len(A.rows)
            self.admit_existing()
            if len(A.rows) == before:      # no memory room: stop opening questions for now
                break

    def free(self):
        """System free + speculative pages (vm_stat, refreshed every 2 s) plus MLX's reusable buffer cache."""
        now = time.time()
        if now - self._free_t > 2:
            vm = subprocess.run(['vm_stat'], capture_output=True, text=True).stdout
            page = int(vm.split('page size of ')[1].split()[0])
            get = lambda k: int(vm.split(k + ':')[1].split()[0].rstrip('.'))
            self._free = (get('Pages free') + get('Pages speculative')) * page
            self._free_t = now
        return self._free + mx.get_cache_memory()

    def room(self, lane, length, leaving=0):
        """Admit a row of this length into lane if the added padded cache fits measured memory."""
        delta = max(0, self.projected(lane, length) - self.total() - leaving) + SLACK
        if self.total() + delta > BUDGET:
            return False
        return (mx.get_active_memory() + delta * KVB <= ACTIVE_LIMIT
                and self.free() - delta * KVB >= FREE_ADMIT)

    def enforce(self):
        """Park one row (shortest row of the fullest long lane) when memory is short; freed buffers only
        show up after the next step, so wait 16 steps between parks."""
        self._since_park += 1
        over = (self.total() > BUDGET or mx.get_active_memory() > ACTIVE_LIMIT + 0.5e9 or self.free() < FREE_PARK)
        if not over or self._since_park < 16:
            return
        cands = [l for l in self.lanes[::-1] if len(l.rows) > 1] or [l for l in self.lanes if l.rows and l.name != 'C']
        if cands:
            self.park(min(cands[0].rows, key=lambda r: r.length()))
            self._since_park = 0
            log(f"park for memory: active {mx.get_active_memory() / 1e9:.2f} GB free {self.free() / 1e9:.2f} GB padded {self.total()}")

    def handle(self, r, t):
        r.ids.append(t)
        L = r.length()
        if r.prompt_resid is None and r.prompt_ref is not None:
            r.prompt_resid = res(r.prompt_ref)
        if r.phase == 'reasoning':
            if t == CLOSE or t in EOS:
                r.final_resid = res(r.prev)
                r.final_kind = 'natural' if t == CLOSE else 'early_eos'
                r.reasoning_len = len(r.ids) - 1
                r.times['close'] = time.time()
                if t in EOS:
                    r.finish = 'early_eos'
                else:
                    r.phase = 'answer'
            elif L >= CONTEXT:
                r.final_resid = res(r.curr)
                r.final_kind, r.reasoning_len, r.finish = 'unfinished', len(r.ids), 'context_limit'
        else:
            if t in EOS:
                r.finish = 'eos'
            elif len(r.ids) - r.reasoning_len - 1 >= ANSWER_CAP:
                r.finish = 'answer_cap'
            elif L >= CONTEXT:
                r.finish = 'context_limit'
        if r.finish:
            r.times['end'] = time.time()
            r.lane.drop(r)
            return
        dest = self.lane_for(L)
        if dest is not r.lane:
            if len(dest.rows) < self.cap[dest.name] and self.room(dest, L, leaving=L):
                self.move(r, dest)
            else:
                self.park(r)

    def save(self, q):
        qdir = out / 'q' / f'{q.n:05d}'
        tmp = qdir.with_name(qdir.name + '.tmp')
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        np.save(tmp / 'resid_final.npy', np.stack([r.final_resid for r in q.rows]))
        np.save(tmp / 'resid_prompt.npy', np.stack([r.prompt_resid for r in q.rows]))
        rows = []
        for r in q.rows:
            natural = r.final_kind == 'natural'
            reasoning = self.m._decode(r.ids[:r.reasoning_len])
            response = self.m._decode(r.ids[r.reasoning_len + 1:]) if natural else ''
            g = grade(response, r.final_kind, r.finish, dict(answer=q.item['answer'], solution=q.item['solution']),
                      ('steer', 'q8', q.item['id'], r.i))
            rows.append(dict(row=r.i, seed=r.seed, ids=r.ids, reasoning_tokens=r.reasoning_len,
                             answer_tokens=len(r.ids) - r.reasoning_len - (1 if natural else 0),
                             final_kind=r.final_kind, finish=r.finish, parks=r.parks, moves=r.moves,
                             times=r.times, reasoning=reasoning, response=response, grade=g))
        meta = dict(n=q.n, id=q.item['id'], subject=q.item['subject'], level=q.item['level'],
                    prompt_ids=q.prompt, answer=q.item['answer'], rows=rows, seconds=time.time() - q.t0,
                    resid_layout='axis 1: index 0 = embedding output, index k = output of block k (1..28), '
                                 'before the final norm, float32; one row per answer',
                    weights='q8', sampling=SAMPLE, context=CONTEXT, answer_cap=ANSWER_CAP, budget_tokens=BUDGET)
        atomic_json(tmp / 'rows.json', meta)
        tmp.rename(qdir)
        c = sum(x['grade']['correct'] for x in rows)
        lens = sorted(x['reasoning_tokens'] for x in rows)
        log(f"q {q.n:5d} {q.item['level']} {q.item['id']:<36} correct {c}/8 reasoning {lens} "
            f"{meta['seconds']:.0f} s")

    def run(self):
        last_log, last_temp, t_start, tok0, hot_since = time.time(), 0.0, time.time(), 0, None
        while True:
            if (out / 'STOP_NOW').exists():
                log('stop now requested'); return 4
            if (out / 'STOP').exists() and not self.inflight:
                log('stop requested, no question in flight'); return 4
            if not (out / 'STOP').exists():
                self.admit()
            else:
                self.admit_existing()
            if not any(l.rows for l in self.lanes):
                if not self.inflight and self.next_n >= len(self.items):
                    log('all questions done'); return 0
                if not self.waiting:
                    time.sleep(0.5)
                    continue
            for lane in self.lanes:
                if not lane.rows:
                    continue
                for resp in lane.step():
                    r = lane.w.rows.get(resp.uid)
                    if r is not None and r.lane is lane and not r.finish:
                        self.tokens += 1
                        self.handle(r, resp.token)
            self.enforce()
            for q in [q for q in self.inflight if all(r.finish for r in q.rows)]:
                self.inflight.remove(q)
                self.save(q)
            now = time.time()
            if now - last_temp > 1:
                last_temp = now
                hot_c, resume_c, sustain = HOT_C, RESUME_C, SUSTAIN_S
                try:
                    th = json.loads((out / 'thermal.json').read_text())
                    hot_c, resume_c, sustain = float(th['hot']), float(th['resume']), float(th.get('sustain', SUSTAIN_S))
                except Exception:
                    pass
                t = hottest()
                if t is not None and t >= hot_c:
                    hot_since = hot_since or now
                else:
                    hot_since = None
                if (hot_since and now - hot_since >= sustain) or thermal_limited():
                    hot_since = None
                    log(f'cooling: hottest {t} C')
                    c0 = time.time()
                    while (hottest() or 0) > resume_c or thermal_limited():
                        self.heartbeat('cooling')
                        time.sleep(5)
                        if (out / 'STOP_NOW').exists():
                            break
                    self.stats['cool_s'] += time.time() - c0
                    log(f'resumed after {time.time() - c0:.0f} s at {hottest()} C')
            if now - last_log > 60:
                rate = (self.tokens - tok0) / (now - last_log)
                last_log, tok0 = now, self.tokens
                log(f"status {rate:.0f} tok/s lanes {[len(l.rows) for l in self.lanes]} waiting "
                    f"{len(self.waiting)} inflight {[q.n for q in self.inflight]} padded {self.total()} "
                    f"active {mx.get_active_memory() / 1e9:.1f} GB peak {mx.get_peak_memory() / 1e9:.1f} GB free {self.free() / 1e9:.1f} GB hot {hottest()} {self.stats}")
                self.heartbeat('running', rate=rate)

    def admit_existing(self):
        self.waiting.sort(key=lambda r: (r.q.n, r.i))
        for r in list(self.waiting):
            lane = self.lane_for(r.length())
            if len(lane.rows) < self.cap[lane.name] and self.room(lane, r.length()):
                self.waiting.remove(r)
                if not r.started:
                    r.started = True
                    r.times['start'] = time.time()
                lane.add(r, r.q.prompt + r.ids)

    def heartbeat(self, state, **kw):
        atomic_json(out / 'status.json', dict(kw, state=state, heartbeat=time.time(), tokens=self.tokens,
                                              inflight=[q.n for q in self.inflight], next_n=self.next_n))


def main():
    out.mkdir(parents=True, exist_ok=True)
    (out / 'q').mkdir(exist_ok=True)
    mpath = out / 'manifest.json'
    if mpath.exists():   # restart in the same folder: finished questions are kept, record the new code
        mpath = out / f"manifest-restart-{time.strftime('%Y%m%dT%H%M%S')}.json"
    if True:
        atomic_json(mpath, dict(
            experiment='9: steering data collection', smoke=SMOKE, started=time.strftime('%Y-%m-%d %H:%M:%S %Z'),
            sources={s: sha(HERE / s) for s in SOURCES}, common_sha=sha(ROOT / 'experiments/overnight/common.py'),
            train_sha=TRAIN_SHA, levels=LEVELS, rotation='L2, L3, L4 one question at a time; within level sha256 '
            'order key eqwen-steer-v1|42|id', rows=ROWS, weights='q8 (8-bit group-64 weights, BF16 KV)',
            sampling=SAMPLE, draws='Gumbel-max, noise = hash(seed, draw index, token id), seed = sha256 '
            'eqwen-steer-decode-v1|42|id|row', context=CONTEXT, answer_cap=ANSWER_CAP, lanes=LANES,
            budget_tokens=BUDGET, memory=dict(active_limit=ACTIVE_LIMIT, free_admit=FREE_ADMIT, free_park=FREE_PARK,
            lane_a_growth=A_GROWTH), kept_questions=sorted(p.name for p in (out / 'q').glob('[0-9]*')), max_questions_in_flight=MAX_Q, cooling=f'pause if >= {HOT_C} C for {SUSTAIN_S} s or macOS thermal limit, resume <= {RESUME_C} C',
            telemetry='meter.py runs for temperature and monitoring only; no energy claim from this run'))
    col = Collector()
    if SMOKE:
        col.items = [dict(id='smoke/easy', subject='smoke', level='Level 0', problem='What is $2+3$?',
                          answer='5', solution='$2+3=\\boxed{5}$')] + col.items[:int(os.environ.get('SMOKE_N', 2))]
    (out / 'order.txt').write_text(''.join(f"{i['level']}\t{i['id']}\n" for i in col.items))
    log(f'start: {len(col.items)} questions, lanes {LANES}, budget {BUDGET}, smoke {SMOKE}')
    code = col.run()
    log(f'exit {code} after {col.tokens} tokens, stats {col.stats}')
    sys.exit(code)


if __name__ == '__main__':
    main()
