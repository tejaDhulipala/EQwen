"""Part 5 worker: MATH train, fixed random order without replacement, 8 sampled answers per question,
BF16 Qwen3-0.6B, thinking mode, up to the 32,768-token context. Saves for every answer the residual
stream (embedding output + all 28 block outputs) at the final thinking token, plus once per question the
residual at the last prompt token. Run by overnight.py: collect.py OUT [--smoke]

Final thinking token = the last token fed before the model sampled </think>. If the answer never closes
thinking (context limit or EOS inside thinking), the residual of the last token fed is saved and flagged.
Answers run lockstep as one batch; finished rows leave the batch. When the cache would exceed the
budget, overflow rows are parked (their tokens kept, cache dropped) and resumed later by re-prefill.
"""
import json, shutil, sys, time
from hashlib import sha256
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import CLOSE, EOS, ROOT, SAMPLE, Model, atomic_json, grade, sha, thermal_limited

out = Path(sys.argv[1])
SMOKE = '--smoke' in sys.argv
ROWS = 8
CONTEXT = 32768
ANSWER_CAP = 2048 if not SMOKE else 48
REASON_CAP_SMOKE = 1500                    # smoke only: forces some rows to the 'unfinished' path
BUDGET = 40_000 if not SMOKE else 3000     # cached tokens summed over rows (BF16: 114,688 B/token, ~5.5 GB)
CHUNK = 512
TRAIN = ROOT / '.work/math_train/train.jsonl'
TRAIN_SHA = 'c6428771c7eaf1b33ad0446f7f3ecb68929b0764b32823368b99891f00a2fbb4'
HOT_C, COOL_C = 90.0, 75.0
LIMIT = 1 if SMOKE else None


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with (out / 'collect.log').open('a') as f:
        f.write(line + '\n')


def heartbeat(**kw):
    atomic_json(out / 'collect_status.json', dict(kw, heartbeat=time.time()))


def hottest():
    try:
        meter = Path((out / 'current_meter').read_text().strip())
        with (meter / 'temp.csv').open('rb') as f:
            f.seek(max(0, (meter / 'temp.csv').stat().st_size - 300))
            line = f.read().decode().strip().split('\n')[-1].split(',')
        return float(line[2])
    except Exception:
        return None


def order():
    assert sha(TRAIN) == TRAIN_SHA, 'training set hash mismatch'
    rows = [json.loads(x) for x in TRAIN.read_text().splitlines()]
    rows = [r for r in rows if r['answer']]  # 7 problems without a boxed answer are excluded
    key = lambda r: sha256(f"eqwen-math-train-v1|42|{r['id']}".encode()).hexdigest()
    return sorted(rows, key=key)


class Row:
    def __init__(self, i):
        self.i, self.ids, self.phase, self.finish = i, [], 'reasoning', None
        self.reasoning_len = None
        self.final_resid = None
        self.final_kind = None
        self.parks = 0
        self.times = dict(start=time.monotonic_ns())


class Collector:
    def __init__(self):
        import mlx.core as mx
        from mlx_lm.models.base import create_attention_mask
        from mlx_lm.models.cache import KVCache
        self.mx, self.mask, self.KVCache = mx, create_attention_mask, KVCache
        self.m = Model('bf16')
        self.inner = self.m._model.model
        self.tied = self.m._model.args.tie_word_embeddings
        self.sampler = self.m._sampler
        mx.set_cache_limit(2 * 1024 ** 3)   # keep MLX's free-buffer pool from holding many GB

    def forward(self, tokens, cache):
        """Last-position logits (B, V) and residuals (B, 29, 1024): embedding output, then each block."""
        mx = self.mx
        h = self.inner.embed_tokens(tokens)
        mask = self.mask(h, cache[0])
        states = [h[:, -1, :]]
        for layer, c in zip(self.inner.layers, cache):
            h = layer(h, mask, c)
            states.append(h[:, -1, :])
        last = self.inner.norm(h[:, -1:, :])
        logits = (self.inner.embed_tokens.as_linear(last) if self.tied else self.m._model.lm_head(last))[:, 0, :]
        return logits, mx.stack(states, axis=1)

    def prefill(self, prefixes):
        mx = self.mx
        cache = [self.KVCache() for _ in self.inner.layers]
        tokens = mx.array(prefixes)
        L = tokens.shape[1]
        for s in range(0, L - 1, CHUNK):
            self.forward(tokens[:, s:min(s + CHUNK, L - 1)], cache)
            mx.eval([c.state for c in cache])
            mx.clear_cache()
        logits, states = self.forward(tokens[:, -1:], cache)
        mx.eval(logits, states)
        return cache, logits, states

    def question(self, item, qdir):
        mx = self.mx
        prompt = self.m.prompt(item['problem'])[2]
        seed = int(sha256(f"eqwen-train-decode-v1|42|{item['id']}".encode()).hexdigest()[:8], 16)
        mx.random.seed(seed)
        mx.reset_peak_memory()
        rows = [Row(i) for i in range(ROWS)]
        groups = [list(range(ROWS))]           # stack of parked groups; rows in a group share a length
        windows, checkpoints, prompt_resid = [], [], None
        step = 0
        while groups:
            active = groups.pop()
            fit = max(1, BUDGET // (len(prompt) + len(rows[active[0]].ids)))
            if len(active) > fit:              # never re-prefill more rows than the budget allows
                groups.append(active[fit:])
                active = active[:fit]
            a = time.monotonic_ns()
            cache, logits, states = self.prefill([prompt + rows[j].ids for j in active])
            if prompt_resid is None:
                prompt_resid = np.array(states[0].astype(mx.float32))
            length = len(prompt) + len(rows[active[0]].ids)
            while active:
                if (out / 'STOP_NOW').exists():
                    raise SystemExit(4)
                logprobs = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
                tok = self.sampler(logprobs)
                mx.eval(tok)
                tok = tok.tolist()
                length += 1
                step += 1
                keep = []
                for b, j in enumerate(active):
                    row, t = rows[j], tok[b]
                    row.ids.append(t)
                    if row.phase == 'reasoning':
                        if t == CLOSE or t in EOS:
                            row.final_resid = np.array(states[b].astype(mx.float32))
                            row.final_kind = 'natural' if t == CLOSE else 'early_eos'
                            row.reasoning_len = len(row.ids) - 1
                            row.times['close'] = time.monotonic_ns()
                            if t in EOS:
                                row.finish = 'early_eos'
                            else:
                                row.phase = 'answer'
                        elif length >= CONTEXT or (SMOKE and len(row.ids) >= REASON_CAP_SMOKE):
                            row.final_resid = np.array(states[b].astype(mx.float32))
                            row.final_kind = 'unfinished'
                            row.reasoning_len = len(row.ids)
                            row.finish = 'context_limit'
                    else:
                        if t in EOS:
                            row.finish = 'eos'
                        elif len(row.ids) - row.reasoning_len - 1 >= ANSWER_CAP:
                            row.finish = 'answer_cap'
                        elif length >= CONTEXT:
                            row.finish = 'context_limit'
                    if row.finish:
                        row.times['end'] = time.monotonic_ns()
                    else:
                        keep.append(b)
                parked = []
                if len(keep) * length > BUDGET and len(keep) > 1:
                    fit = max(1, BUDGET // length)
                    keep, parked = keep[:fit], keep[fit:]
                    for b in parked:
                        rows[active[b]].parks += 1
                if parked:
                    groups.append([active[b] for b in parked])
                if len(keep) < len(active):
                    if keep:
                        idx = mx.array(keep)
                        for c in cache:
                            c.keys, c.values = c.keys[idx], c.values[idx]
                            mx.eval(c.keys, c.values)  # release the old full-batch buffers now
                        tok = [tok[b] for b in keep]
                    active = [active[b] for b in keep]
                    mx.clear_cache()
                if not active:
                    break
                if step % 128 == 0:
                    checkpoints.append([time.monotonic_ns(), step, len(active), length])
                    heartbeat(state='running', id=item['id'], step=step, active=len(active), length=length)
                    if step % 1024 == 0:
                        t = hottest()
                        if (t is not None and t >= HOT_C) or thermal_limited():
                            log(f'cooling mid-question at {t} C')
                            c0 = time.time()
                            while time.time() - c0 < 900 and ((hottest() or 0) > COOL_C or thermal_limited()):
                                heartbeat(state='cooling', id=item['id'])
                                time.sleep(5)
                            windows.append(dict(cooling_s=time.time() - c0))
                logits, states = self.forward(mx.array(tok)[:, None], cache)
            del cache
            mx.clear_cache()
            windows.append(dict(start_ns=a, end_ns=time.monotonic_ns()))
        windows.append(dict(peak_memory_bytes=mx.get_peak_memory()))
        return prompt, seed, rows, prompt_resid, windows, checkpoints

    def save(self, item, qdir, prompt, seed, rows, prompt_resid, windows, checkpoints):
        tmp = qdir.with_name(qdir.name + '.tmp')
        if tmp.exists():
            shutil.rmtree(tmp)
        tmp.mkdir(parents=True)
        np.save(tmp / 'resid_final.npy', np.stack([r.final_resid for r in rows]))
        np.save(tmp / 'resid_prompt.npy', prompt_resid[None] if prompt_resid.ndim == 1 else prompt_resid)
        out_rows = []
        for r in rows:
            reasoning = self.m._decode(r.ids[:r.reasoning_len])
            response = self.m._decode(r.ids[r.reasoning_len + 1:]) if r.final_kind == 'natural' else ''
            g = grade(response, r.final_kind, r.finish, dict(answer=item['answer'], solution=item['solution']),
                      ('part5', 'bf16', item['id'], r.i))
            out_rows.append(dict(row=r.i, ids=r.ids, reasoning_tokens=r.reasoning_len,
                                 answer_tokens=len(r.ids) - r.reasoning_len - (1 if r.final_kind == 'natural' else 0),
                                 final_kind=r.final_kind, finish=r.finish, parks=r.parks, times=r.times,
                                 reasoning=reasoning, response=response, grade=g))
        meta = dict(id=item['id'], subject=item['subject'], level=item['level'], seed=seed, prompt_ids=prompt,
                    answer=item['answer'], rows=out_rows, windows=windows, checkpoints=checkpoints,
                    resid_layout='index 0 = embedding output, index k = output of block k (1..28), float32',
                    sampling=SAMPLE, context=CONTEXT, answer_cap=ANSWER_CAP, budget_tokens=BUDGET)
        atomic_json(tmp / 'rows.json', meta)
        tmp.rename(qdir)
        return out_rows


def main():
    items = order()[:LIMIT] if LIMIT else order()
    if SMOKE:  # exercise the natural-close and grading path on an easy problem
        items = [dict(id='smoke/easy', subject='smoke', level='0', problem='What is $2+3$?', answer='5',
                      solution='$2+3=\\boxed{5}$')] + items
    col = Collector()
    qroot = out / 'part5'
    qroot.mkdir(exist_ok=True)
    (out / 'part5_order.txt').write_text(''.join(i['id'] + '\n' for i in items)) if not (out / 'part5_order.txt').exists() else None
    for n, item in enumerate(items):
        qdir = qroot / f"{n:05d}"
        if qdir.exists():
            continue
        if (out / 'STOP').exists():
            log('stop requested'); sys.exit(4)
        attempts_path = out / 'part5_attempts.json'
        attempts = json.loads(attempts_path.read_text()) if attempts_path.exists() else {}
        if attempts.get(item['id'], 0) >= 2:      # crashed twice: skip it, visibly
            qdir.mkdir()
            atomic_json(qdir / 'FAILED.json', dict(id=item['id'], attempts=attempts[item['id']]))
            log(f"part5 {n:5d} {item['id']} SKIPPED after {attempts[item['id']]} failed attempts")
            continue
        attempts[item['id']] = attempts.get(item['id'], 0) + 1
        atomic_json(attempts_path, attempts)
        t0 = time.time()
        res = col.question(item, qdir)
        rows = col.save(item, qdir, *res)
        tokens = sum(len(r['ids']) for r in rows)
        log(f"part5 {n:5d} {item['id']} {tokens} tokens in {time.time() - t0:.0f} s "
            f"({tokens / (time.time() - t0):.0f} tok/s) correct {sum(r['grade']['correct'] for r in rows)}/8 "
            f"natural {sum(r['final_kind'] == 'natural' for r in rows)}/8 parks {sum(r['parks'] for r in rows)} "
            f"peak {res[4][-1]['peak_memory_bytes'] / 1e9:.1f} GB")
    (out / 'PART5_DONE').touch()


if __name__ == '__main__':
    main()
