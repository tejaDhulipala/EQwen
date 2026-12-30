"""Parts 1-4 worker: MATH-500 positions 1-100, v1 decoding (8,192 reasoning cap, forced answer, 2,048 answer cap).

Parts 1-3: BF16, 4-bit and 8-bit weights (BF16 KV), interleaved per question, order rotating through all
six permutations. Part 4: 4-bit weights + 8-bit KV on positions 1-20, then the pre-registered skip rule,
then 21-100 if it passes. Run by overnight.py: bench.py OUT METER_DIR [--smoke]
Exit codes: 0 done, 3 preflight failed (fatal), 4 stop requested, other = fault (supervisor retries).
"""
import itertools, json, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from common import (ARMS, Model, Tail, SMC_COLS, ZEUS_COLS, atomic_json, degenerate, grade, math500,
                    thermal_limited, window_energy)

out, meter = Path(sys.argv[1]), Path(sys.argv[2])
SMOKE = '--smoke' in sys.argv
N = 2 if SMOKE else 100
CAPS = dict(reasoning_cap=256, answer_cap=32) if SMOKE else {}
IDLE_S = 20 if SMOKE else 300
GAP_S = 3
PART4_CHECK = 2 if SMOKE else 20
RULE = dict(min_saving_both_meters=0.10, max_fewer_correct=2, max_degenerate=0)  # skip if violated
PERMS = list(itertools.permutations(['bf16', 'q4', 'q8']))
HOT_C, COOL_C, MAX_COOL_S = 90.0, 75.0, 900

smc = Tail(meter / 'smc.csv', SMC_COLS, 12000)
zeus = Tail(meter / 'zeus.csv', ZEUS_COLS, 1200)
temp = Tail(meter / 'temp.csv', ['hottest_c', 'mean_c'], 1200)
status = {}


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with (out / 'worker.log').open('a') as f:
        f.write(line + '\n')


def heartbeat(**kw):
    status.update(kw, heartbeat=time.time())
    atomic_json(out / 'status.json', status)


def stop_requested():
    return (out / 'STOP').exists() or (out / 'STOP_NOW').exists()


def hottest():
    temp.update()
    last = temp.last()
    return last[1]['hottest_c'] if last else None


def thermal_gate():
    t = hottest()
    if (t is not None and t < HOT_C) and not thermal_limited():
        return None
    start = time.time()
    log(f'cooling: hottest {t} C, thermal limit {thermal_limited()}')
    while time.time() - start < MAX_COOL_S:
        heartbeat(state='cooling', hottest_c=hottest())
        time.sleep(5)
        t = hottest()
        if t is not None and t <= COOL_C and not thermal_limited():
            break
    waited = time.time() - start
    log(f'cooled for {waited:.0f} s, hottest now {t} C')
    with (out / 'cooldowns.jsonl').open('a') as f:
        f.write(json.dumps(dict(start=start, seconds=waited, end_c=t)) + '\n')
    return waited


def energy(a, b, tries=4):
    for _ in range(tries):
        smc.update(), zeus.update()
        e = window_energy(smc, zeus, a, b)
        if e is not None:
            return e
        time.sleep(1.5)
    raise RuntimeError(f'telemetry does not cover window {a}-{b}')


def idle(name):
    path = out / f'idle_{name}.json'
    if path.exists():
        return json.loads(path.read_text())
    log(f'idle capture {name}: {IDLE_S} s')
    a = time.monotonic_ns()
    while time.monotonic_ns() - a < IDLE_S * 1e9:
        heartbeat(state=f'idle_{name}')
        time.sleep(5)
    b = time.monotonic_ns()
    e = energy(a, b)
    rec = dict(start_ns=a, end_ns=b, energy=e, mean_w={k: v / e['seconds'] for k, v in e.items() if k != 'seconds'},
               hottest_c=hottest())
    atomic_json(path, rec)
    log(f"idle {name}: PDTR {rec['mean_w']['pdtr']:.3f} W, Zeus sum {rec['mean_w']['zeus_sum']:.3f} W")
    return rec


def preflight(models, idle_rec, name='preflight'):
    """Fail closed unless every required domain records sanely over a representative decode."""
    path = out / f'{name}.json'
    checks = {}
    for arm, model in models.items():
        r = model.infer('What is 1 + 1?', 0xE200, reasoning_cap=512, answer_cap=16)
        time.sleep(GAP_S)
        e = energy(r['start_ns'], r['end_ns'])
        w = {k: v / e['seconds'] for k, v in e.items() if k != 'seconds'}
        ok = dict(covered=True,
                  pdtr_above_idle=w['pdtr'] > idle_rec['mean_w']['pdtr'] + 3,
                  gpu=w['gpu_mj'] > 1, dram=w['dram_mj'] > 0.5, cpu=w['cpu_total_mj'] > 0,
                  components_below_pdtr=w['zeus_sum'] < w['pdtr'],
                  temperature=hottest() is not None)
        checks[arm] = dict(seconds=e['seconds'], mean_w=w, tokens=r['sampled_count'], checks=ok, kv=r['kv'])
        log(f"preflight {arm}: {e['seconds']:.1f} s, PDTR {w['pdtr']:.2f} W, GPU {w['gpu_mj']:.2f} W, "
            f"DRAM {w['dram_mj']:.2f} W, CPU {w['cpu_total_mj']:.2f} W, all ok {all(ok.values())}")
    passed = all(all(c['checks'].values()) for c in checks.values())
    atomic_json(path if passed else out / f'{name}_FAILED.json', dict(passed=passed, arms=checks))
    if not passed:
        log('PREFLIGHT FAILED: no scored inference')
        sys.exit(3)


def run(models, arm, item):
    path = out / 'records' / arm / f"{item['position']:03d}.json"
    if path.exists():
        return json.loads(path.read_text())
    if stop_requested():
        sys.exit(4)
    cooled = thermal_gate()
    pos = item['position']
    heartbeat(state='running', arm=arm, position=pos)

    def emit(kind, **f):
        if kind == 'checkpoint':
            heartbeat(state='running', arm=arm, position=pos, phase=f.get('phase'), tokens=f.get('phase_tokens'))
    t0 = hottest()
    c0 = time.process_time()
    r = models[arm].infer(item['problem'], item['seed'], emit, **CAPS)
    cpu_s = time.process_time() - c0
    t1 = hottest()
    time.sleep(GAP_S)
    e = energy(r['start_ns'], r['end_ns'])
    phases = {name: energy(a, b) for name, (a, b) in r['phases'].items() if b - a > 0}
    g = grade(r['response'], r['transition'], r['finish_reason'],
              dict(answer=item['answer'], solution=item['solution']), (out.name, arm, item['unique_id'], pos))
    rec = dict(arm=arm, weights=ARMS[arm][0], kv_bits=ARMS[arm][1], position=pos, unique_id=item['unique_id'],
               seed=item['seed'], energy=e, phase_energy=phases, grade=g,
               degenerate=degenerate(r['sampled_ids']), hottest_c_start=t0, hottest_c_end=t1,
               cooled_s_before=cooled, process_cpu_s=cpu_s, model=models[arm].info,
               result={k: v for k, v in r.items() if k not in ('transcript',)})
    path.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(path, rec)
    log(f"{arm} {pos:3d} {r['sampled_count']:5d} tok {e['seconds']:6.1f} s PDTR {e['pdtr']:6.1f} J "
        f"Zeus {e['zeus_sum']:6.1f} J forced {r['forced']} hot {t1}")
    return rec


def part4_decision(models_q4kv8):
    path = out / 'part4_decision.json'
    if path.exists():
        return json.loads(path.read_text())
    ids = range(1, PART4_CHECK + 1)
    load = lambda arm: [json.loads((out / 'records' / arm / f'{p:03d}.json').read_text()) for p in ids]
    q4, kv = load('q4'), load('q4kv8')
    tok = lambda rs: sum(r['result']['sampled_count'] for r in rs)
    per = {m: {name: sum(r['energy'][m] for r in rs) / tok(rs) for name, rs in (('q4', q4), ('q4kv8', kv))}
           for m in ('pdtr', 'zeus_sum')}
    saving = {m: 1 - per[m]['q4kv8'] / per[m]['q4'] for m in per}
    correct = {n: sum(r['grade']['correct'] for r in rs) for n, rs in (('q4', q4), ('q4kv8', kv))}
    degen = {n: sum(r['degenerate'] for r in rs) for n, rs in (('q4', q4), ('q4kv8', kv))}
    reasons = []
    if min(saving.values()) < RULE['min_saving_both_meters']:
        reasons.append('energy per sampled token not at least 10% lower on both meters')
    if correct['q4'] - correct['q4kv8'] > RULE['max_fewer_correct']:
        reasons.append('3 or more fewer correct')
    if degen['q4kv8'] > RULE['max_degenerate']:
        reasons.append('degenerate answer')
    j_q = {m: {n: sum(r['energy'][m] for r in rs) / len(rs) for n, rs in (('q4', q4), ('q4kv8', kv))}
           for m in ('pdtr', 'zeus_sum')}
    j_c = {m: {n: (sum(r['energy'][m] for r in rs) / correct[n] if correct[n] else None)
               for n, rs in (('q4', q4), ('q4kv8', kv))} for m in ('pdtr', 'zeus_sum')}
    d = dict(rule=RULE, positions=list(ids), j_per_sampled_token=per, saving=saving, correct=correct,
             j_per_question=j_q, j_per_correct=j_c,
             degenerate=degen, skip=bool(reasons), reasons=reasons,
             caveat='Plain 4-bit ran interleaved earlier; 4-bit + 8-bit KV ran afterwards, so time and '
                    'machine state differ between the two.')
    atomic_json(path, d)
    log(f"part 4 decision: skip={d['skip']} {reasons} saving {saving} correct {correct} degenerate {degen}")
    return d


def main():
    heartbeat(state='starting')
    items = math500(N)
    idle_rec = idle('start')
    done = lambda arm, n: all((out / 'records' / arm / f'{p:03d}.json').exists() for p in range(1, n + 1))
    if not done('bf16', N) or not done('q4', N) or not done('q8', N):
        models = {arm: Model(*ARMS[arm]) for arm in ('bf16', 'q4', 'q8')}
        if not (out / 'preflight.json').exists():
            preflight(models, idle_rec)
        for item in items:
            for arm in PERMS[(item['position'] - 1) % len(PERMS)]:
                run(models, arm, item)
        del models
        import mlx.core as mx
        mx.clear_cache()
    idle('after_parts_1_3')
    if not done('q4kv8', N):
        models = {'q4kv8': Model(*ARMS['q4kv8'])}
        if not (out / 'preflight_part4.json').exists():
            preflight(models, idle_rec, 'preflight_part4')
        for item in items[:PART4_CHECK]:
            run(models, 'q4kv8', item)
        d = part4_decision(models)
        if not d['skip']:
            for item in items[PART4_CHECK:]:
                run(models, 'q4kv8', item)
    idle('end')
    heartbeat(state='bench_done')
    (out / 'BENCH_DONE').touch()
    log('parts 1-4 complete')


if __name__ == '__main__':
    main()
