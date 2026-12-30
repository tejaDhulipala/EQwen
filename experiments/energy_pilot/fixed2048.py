"""Exactly 2,048 sampled tokens per request, BF16 vs 4-bit weights + 4-bit KV.

Run from the EQwen root:  fixed2048.py OUT [--preflight]
Stop tokens are recorded, fed back and ignored, so every request does equal work.
Two frozen MATH-500 questions (positions 1 and 2) per arm, order ABBA.
Arms: bf16; q4 = 4-bit weights + 4-bit KV; w4 = 4-bit weights + BF16 KV.
"""
import csv, json, subprocess, sys, time
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
TOKENS, SETTLE = 2048, 12
FULL = [('bf16', 0), ('w4', 0), ('w4', 1), ('bf16', 1)]
PRE = [('bf16', 0), ('q4', 0)]


def load_questions(count):
    from infer import V1, WORK, questions
    _, hashes = questions()                       # verifies both input files
    data = (WORK / 'test.jsonl').read_text(encoding='utf-8').splitlines()
    items = []
    with (V1 / 'order.csv').open(newline='', encoding='utf-8') as f:
        for row in list(csv.DictReader(f))[:count]:
            item = json.loads(data[int(row['source_row_zero_based'])])
            uid = item['unique_id']
            assert uid == row['unique_id']
            seed = int(sha256(f'eqwen-decode-v1|42|0|{uid}'.encode()).hexdigest()[:8], 16)
            items.append((int(row['position']), uid, item['problem'], seed))
    return items, hashes


def block(out, index, arm, group, size):
    from infer import EOS, Pilot, PilotSteps
    items, hashes = load_questions(20)
    items = items[group * size:(group + 1) * size]
    model = Pilot('bf16' if arm == 'bf16' else 'q4')
    if arm == 'w4':
        from mlx_lm.models.cache import KVCache
        model.cache_type, model.q4 = KVCache, False
    model.info['arm'] = arm
    mx = model._mx

    def generate(ids, seed, count):
        mx.synchronize()
        mx.synchronize(model._stream)
        start, cpu0 = time.monotonic_ns(), time.process_time()
        with mx.stream(model._stream):
            mx.random.seed(seed)
            step = PilotSteps(model)
            cur = step.draw(step.prefill(ids))
            prefilled = time.monotonic_ns()
            step.queue(cur)
            sampled = []
            for _ in range(count - 1):            # one queued lookahead, none discarded
                nxt = step.draw(step.feed(cur))
                step.queue(nxt)
                sampled.append(step.read(cur))
                cur = nxt
            sampled.append(step.read(cur))
            step.sync(cur)
            end, cpu1 = time.monotonic_ns(), time.process_time()
            assert len(sampled) == count
            assert all(x == len(ids) + count - 1 for x in step.offsets())
            return sampled, start, prefilled, end, step.cache, cpu1 - cpu0

    prompts = [model.prompt(q[2])[2] for q in items]
    assert type(PilotSteps(model).cache[0]).__name__ == ('KVCache' if arm != 'q4' else 'QuantizedKVCache')
    generate(model.prompt('What is 1 + 1?')[2], 123, 256)      # warm-up, excluded
    time.sleep(SETTLE)
    raw = []
    for (pos, uid, _, seed), ids in zip(items, prompts):
        sampled, start, prefilled, end, cache, cpu_s = generate(ids, seed, TOKENS)
        raw.append(dict(position=pos, unique_id=uid, seed=seed, prompt_ids=ids, ids=sampled,
                        start_ns=start, prefilled_ns=prefilled, end_ns=end, process_cpu_s=cpu_s))
    time.sleep(SETTLE)
    kv = model.validate_kv(cache)
    for r in raw:
        r['stop_positions'] = [i for i, t in enumerate(r['ids']) if t in EOS]
        r['text'] = model._decode(r['ids'])
    with (out / f'block-{index}.json').open('x') as f:
        json.dump(dict(index=index, arm=arm, group=group, requests=raw, kv=kv,
                       model=model.info, input_sha256=hashes), f)
    print(index, arm, group, [round((r['end_ns'] - r['start_ns']) / 1e9, 2) for r in raw], flush=True)


def tail(path, count):
    with path.open('rb') as f:
        header = f.readline().decode().strip().split(',')
        f.seek(max(f.tell(), path.stat().st_size - 200 * count))
        lines = f.read().decode().split('\n')[:-1]
    rows = [line.split(',') for line in lines]
    return [dict(zip(header, r)) for r in rows if len(r) == len(header)][-count:]


def supervise(out, preflight):
    out.mkdir(parents=True, exist_ok=False)
    schedule, size = (PRE, 1) if preflight else (FULL, 1)
    sources = [HERE / n for n in ('fixed2048.py', 'fixed2048_report.py', 'meter.py', 'infer.py')]
    (out / 'manifest.json').write_text(json.dumps(dict(
        schedule=schedule, questions_per_block=size, tokens=TOKENS, settle_s=SETTLE, preflight=preflight,
        stop_tokens='recorded and ignored', started=time.strftime('%FT%T%z'),
        instrument_scope='PDTR: internal DC estimate, not wall power. Zeus: CPU, GPU, DRAM, ANE '
                         'counters. Neither independently calibrated. Never add them.',
        sources={p.name: sha256(p.read_bytes()).hexdigest() for p in sources}), indent=2))
    meter = subprocess.Popen([sys.executable, '-u', HERE / 'meter.py', out, 'models'])

    def health():
        if meter.poll() is not None:
            raise RuntimeError('Meter exited')
        smc, zeus = tail(out / 'models_smc.csv', 50), tail(out / 'models_zeus.csv', 10)
        now = time.monotonic_ns()
        if now - int(smc[-1]['end_ns']) > 2.5e9 or now - int(zeus[-1]['end_ns']) > 2.5e9:
            raise RuntimeError('Stale telemetry')
        if len(smc) == 50 and len({r['PDTR'] for r in smc}) < 2:
            raise RuntimeError('PDTR stalled')
        if len(zeus) == 10 and zeus[0]['dram_mj'] == zeus[-1]['dram_mj']:
            raise RuntimeError('DRAM stalled')
        return zeus[-1]

    try:
        time.sleep(6)
        for i, (arm, group) in enumerate(schedule, 1):
            before = health()
            proc = subprocess.Popen([sys.executable, '-u', __file__, out, '--block',
                                     str(i), arm, str(group), str(size)])
            try:
                while proc.poll() is None:
                    time.sleep(1)
                    health()
                if proc.returncode:
                    raise RuntimeError(f'Block {i} failed')
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
            after = health()
            for key in ('cpu_total_mj', 'gpu_mj', 'dram_mj'):
                if int(after[key]) <= int(before[key]):
                    raise RuntimeError(f'Frozen channel {key}')
        time.sleep(4)
    finally:
        (out / 'stop').touch()
        if meter.wait(timeout=10):
            raise RuntimeError('Meter failure')
    (out / 'COMPLETE').touch()


if __name__ == '__main__':
    out = Path(sys.argv[1])
    if '--block' in sys.argv:
        i, arm, group, size = sys.argv[3:7]
        block(out, int(i), arm, int(group), int(size))
    else:
        supervise(out, '--preflight' in sys.argv)
