"""Experiment 10: GPU generation of MATH train L2-4 answers for the steering dataset (see context/index/RUNPOD.md).

Runs on a RunPod pod with vLLM. For each question: 8 answers, each its own request and seed.
Phase 1 samples reasoning from the exact Qwen3 prompt ids (ending '<think>\\n') and stops at '</think>'
(151668), EOS or the 32,768-token context. Phase 2 continues from prompt + reasoning + '</think>' with at
most 2,048 answer tokens (the Mac collector's answer cap), stopping at EOS. No energy claims: data only.

Questions are fed in order n = 0, 1, ... with a bounded number in flight, so vLLM's scheduler stays full.
Finished questions go to gzip JSONL parts written atomically; restarts skip finished questions.
Only questions with n < TARGET (and n % m == k for --shard k/m) are fed. Stops when all are done, or at DEADLINE (unix seconds), or on a STOP file.

Usage: python gen.py --questions questions.jsonl --out out --target 1000 --deadline <epoch> [--fake]
"""
import argparse, asyncio, gzip, json, os, sys, time
from pathlib import Path

CLOSE = 151668
EOS = (151643, 151645)
CONTEXT = 32768
ANSWER_CAP = 2048
SAMPLES = 8
MODEL = 'Qwen/Qwen3-0.6B'
SAMPLING = dict(temperature=0.6, top_p=0.95, top_k=20, min_p=0.0, repetition_penalty=1.0,
                presence_penalty=0.0, frequency_penalty=0.0)


def seed_of(n, i, phase):
    return (n * SAMPLES + i + 1) + (0 if phase == 1 else 10_000_000)


def log(msg):
    print(time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()), msg, flush=True)


def atomic_write(path, data: bytes):
    tmp = path.with_name(path.name + '.tmp')
    with open(tmp, 'wb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def done_questions(out):
    done = set()
    for p in sorted(out.glob('part-*.jsonl.gz')):
        with gzip.open(p, 'rt') as f:
            for line in f:
                done.add(json.loads(line)['n'])
    return done


class Engine:
    """Thin wrapper so the same driver runs on vLLM or on a fake generator (laptop tests)."""

    def __init__(self, fake, gpu_util, max_seqs):
        self.fake = fake
        if fake:
            self.info = dict(engine='fake')
            return
        import vllm
        from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
        self.SamplingParams = SamplingParams
        try:
            from vllm.sampling_params import RequestOutputKind
            self.final_only = dict(output_kind=RequestOutputKind.FINAL_ONLY)
        except Exception:
            self.final_only = {}
        args = AsyncEngineArgs(model=MODEL, dtype='bfloat16', max_model_len=CONTEXT,
                               gpu_memory_utilization=gpu_util, enable_prefix_caching=True,
                               max_num_seqs=max_seqs, seed=0, generation_config='vllm')
        self.engine = AsyncLLMEngine.from_engine_args(args)
        import torch
        from huggingface_hub import HfApi
        try:
            rev = HfApi().model_info(MODEL).sha
        except Exception as e:  # recorded, not fatal
            rev = f'unknown ({e})'
        self.info = dict(engine='vllm', vllm=vllm.__version__, torch=torch.__version__, model=MODEL,
                         model_revision=rev, gpu=torch.cuda.get_device_name(0),
                         engine_args=dict(dtype='bfloat16', max_model_len=CONTEXT, gpu_memory_utilization=gpu_util,
                                          enable_prefix_caching=True, max_num_seqs=max_seqs, generation_config='vllm'))
        self.counter = 0

    async def run(self, prompt_ids, max_tokens, seed, stop_ids):
        """Returns (token_ids, text, finish_reason, stop_reason). token_ids exclude a trailing stop token."""
        if self.fake:
            import random
            rng = random.Random(seed)
            await asyncio.sleep(rng.random() * 0.02)
            k = min(max_tokens, rng.choice([5, 50, 400, 3000]))
            ids = [rng.randrange(1000, 2000) for _ in range(k)]
            if k < max_tokens:
                stop = rng.choice(list(stop_ids))
                return ids, ' '.join(map(str, ids)), 'stop', stop
            return ids, ' '.join(map(str, ids)), 'length', None
        sp = self.SamplingParams(n=1, max_tokens=max_tokens, seed=seed, stop_token_ids=list(stop_ids),
                                 ignore_eos=False, skip_special_tokens=False, **SAMPLING, **self.final_only)
        self.counter += 1
        rid = f'r{self.counter}'
        final = None
        async for out in self.engine.generate({'prompt_token_ids': prompt_ids}, sp, rid):
            final = out
        o = final.outputs[0]
        ids = list(o.token_ids)
        stop = o.stop_reason
        last = ids[-1] if ids else None
        if o.finish_reason == 'stop' and last in stop_ids:
            # EOS or a stop token id ends up as the last generated id; record it as stop_reason, drop it from ids.
            stop = last if stop is None else stop
            ids = ids[:-1]
        return ids, o.text, o.finish_reason, stop

    def abort_all(self):
        pass


async def answer(eng, q, i, stats):
    p = q['prompt_ids']
    t0 = time.time()
    s1 = seed_of(q['n'], i, 1)
    r_ids, r_text, fin1, stop1 = await eng.run(p, CONTEXT - len(p), s1, (CLOSE,) + EOS)
    t_close = time.time()
    rec = dict(i=i, seed_reasoning=s1, reasoning_ids=r_ids, reasoning_text=r_text,
               reasoning_tokens=len(r_ids), phase1_finish=fin1, phase1_stop=stop1, t_start=t0, t_close=t_close)
    stats['tokens'] += len(r_ids) + (1 if stop1 is not None else 0)
    if fin1 == 'stop' and stop1 == CLOSE:
        rec['final_kind'] = 'natural'
        ctx = p + r_ids + [CLOSE]
        room = CONTEXT - len(ctx)
        if room <= 0:
            rec.update(answer_ids=[], answer_text='', answer_tokens=0, finish='context_limit', t_end=time.time())
            return rec
        s2 = seed_of(q['n'], i, 2)
        a_ids, a_text, fin2, stop2 = await eng.run(ctx, min(ANSWER_CAP, room), s2, EOS)
        stats['tokens'] += len(a_ids) + (1 if stop2 is not None else 0)
        if fin2 == 'stop' and stop2 in EOS:
            finish = 'eos'
        elif room <= ANSWER_CAP:
            finish = 'context_limit'
        else:
            finish = 'answer_cap'
        rec.update(seed_answer=s2, answer_ids=a_ids, answer_text=a_text, answer_tokens=len(a_ids),
                   phase2_finish=fin2, phase2_stop=stop2, finish=finish, t_end=time.time())
    elif fin1 == 'stop' and stop1 in EOS:
        rec.update(final_kind='early_eos', answer_ids=[], answer_text='', answer_tokens=0, finish='early_eos',
                   t_end=t_close)
    else:
        rec.update(final_kind='unfinished', answer_ids=[], answer_text='', answer_tokens=0, finish='context_limit',
                   t_end=t_close)
    return rec


async def question(eng, q, stats):
    t0 = time.time()
    samples = await asyncio.gather(*(answer(eng, q, i, stats) for i in range(SAMPLES)))
    return dict(n=q['n'], id=q['id'], level=q['level'], subject=q['subject'], prompt_len=len(q['prompt_ids']),
                gpu=eng.info.get('gpu', 'fake'), samples=samples, seconds=time.time() - t0)


async def main_async(a):
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    qs = [json.loads(line) for line in open(a.questions)]
    assert [q['n'] for q in qs] == list(range(len(qs))), 'questions must be in n order'
    k, m = map(int, a.shard.split('/'))
    done = done_questions(out)
    only = set(json.load(open(a.only))) if a.only else None
    todo = [q for q in qs if q['n'] not in done and q['n'] < a.target and q['n'] % m == k
            and (only is None or q['n'] in only)]
    if a.order == 'desc':
        todo.reverse()
    log(f'{len(done)} questions already done, {len(todo)} below target {a.target} to do, order {a.order}')

    def bound():
        # Split point between two pods working from opposite ends, set by the laptop in out/bound.
        # asc feeds n < bound; desc feeds n >= bound. Missing file: asc -> target, desc -> 0.
        try:
            return int((out / 'bound').read_text().strip())
        except Exception:
            return a.target if a.order == 'asc' else 0

    def in_range(q):
        b = bound()
        return q['n'] < b if a.order == 'asc' else q['n'] >= b
    eng = Engine(a.fake, a.gpu_util, a.max_seqs)
    t_start = time.time()
    stats = dict(tokens=0)
    manifest_path = out / 'manifest.json'
    prior = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    sessions = prior.get('sessions', [])
    session = dict(start=t_start, info=eng.info, sampling=SAMPLING, context=CONTEXT, answer_cap=ANSWER_CAP,
                   samples=SAMPLES, target=a.target, deadline=a.deadline, gpu_price_per_hr=a.price,
                   seeds='reasoning seed n*8+i+1, answer seed +10,000,000', in_flight=a.in_flight, shard=a.shard, order=a.order)
    sessions.append(session)
    part_no = len(list(out.glob('part-*.jsonl.gz')))
    buf, last_flush = [], time.time()
    total_done = len(done)

    def flush(reason):
        nonlocal buf, part_no, last_flush
        if buf:
            data = gzip.compress(''.join(json.dumps(r) + '\n' for r in buf).encode())
            atomic_write(out / f'part-{part_no:05d}.jsonl.gz', data)
            part_no += 1
            buf = []
        last_flush = time.time()
        el = time.time() - t_start
        session.update(end=time.time(), tokens=stats['tokens'], tokens_per_s=stats['tokens'] / max(el, 1e-9),
                       questions_done_total=total_done, stop_reason=reason)
        atomic_write(manifest_path, json.dumps(dict(sessions=sessions), indent=1).encode())

    tasks, pos = set(), 0
    fed = []
    stop_reason = 'range_done'
    last_log = 0
    while True:
        while len(tasks) < a.in_flight and pos < len(todo) and in_range(todo[pos]):
            tasks.add(asyncio.ensure_future(question(eng, todo[pos], stats)))
            fed.append(todo[pos]['n'])
            pos += 1
        if not tasks:
            break
        fin, tasks = await asyncio.wait(tasks, timeout=5, return_when=asyncio.FIRST_COMPLETED)
        for t in fin:
            r = t.result()
            buf.append(r)
            total_done += 1
        now = time.time()
        if len(buf) >= a.part_size or (buf and now - last_flush > a.flush_s):
            flush('running')
        if now - last_log > 60:
            el = now - t_start
            st = dict(t=now, done_total=total_done, in_flight=len(tasks), fed_last=fed[-1] if fed else None,
                      fed=len(fed), bound=bound(), tokens=stats['tokens'], tok_s=stats['tokens'] / el, elapsed_h=el / 3600)
            atomic_write(out / 'status.json', json.dumps(st).encode())
            log(' '.join(f'{k}={v:.1f}' if isinstance(v, float) else f'{k}={v}' for k, v in st.items() if k != 't'))
            last_log = now
        if a.deadline and now >= a.deadline:
            stop_reason = 'deadline'
            break
        if (out / 'STOP').exists():
            stop_reason = 'stop_file'
            break
    for t in tasks:
        t.cancel()
    flush(stop_reason)
    log(f'stopped: {stop_reason}; {total_done} questions done; {stats["tokens"]} tokens this session')
    (out / 'DONE').write_text(stop_reason + '\n')
    os._exit(0)  # do not wait for in-flight requests


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--questions', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--target', type=int, default=1000)
    ap.add_argument('--deadline', type=float, default=0)
    ap.add_argument('--price', type=float, default=0)
    ap.add_argument('--in-flight', type=int, default=64)
    ap.add_argument('--max-seqs', type=int, default=512)
    ap.add_argument('--gpu-util', type=float, default=0.92)
    ap.add_argument('--part-size', type=int, default=25)
    ap.add_argument('--flush-s', type=float, default=300)
    ap.add_argument('--shard', default='0/1', help='k/m: only questions with n %% m == k')
    ap.add_argument('--only', default='', help='JSON list of question numbers to run (others skipped)')
    ap.add_argument('--order', choices=['asc', 'desc'], default='asc')
    ap.add_argument('--fake', action='store_true')
    a = ap.parse_args()
    asyncio.run(main_async(a))


if __name__ == '__main__':
    main()
