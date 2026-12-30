"""Supervisor for the overnight run: meter + Parts 1-4 (bench.py) + Part 5 (collect.py).

Run from the EQwen root inside tmux:  caffeinate -ims .work/venv/bin/python -u experiments/overnight/overnight.py OUT [--smoke]
Stop: touch OUT/STOP (finish the current request/question). OUT/STOP_NOW also abandons a Part 5 question mid-way.
Restarting with the same OUT resumes: finished records and questions are skipped.

Parts 1-4 fail closed: a meter fault kills the worker (the in-flight request is discarded and rerun) and
restarts the meter in a new segment. After 4 consecutive faults with no new record, Parts 1-4 are
abandoned and Part 5 begins.
Part 5 needs no energy claim: meter faults only restart the meter. Disk below 3 GB stops everything.
"""
import json, shutil, subprocess, sys, time
from hashlib import sha256
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from common import Tail, atomic_json

out = Path(sys.argv[1])
SMOKE = '--smoke' in sys.argv
PY = sys.executable
SOURCES = ['overnight.py', 'common.py', 'meter.py', 'bench.py', 'collect.py']
segment = max([int(p.name[6:]) for p in out.glob('meter-[0-9][0-9]')], default=0)
meter_proc = None


def log(msg):
    line = f"{time.strftime('%Y-%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    with (out / 'supervisor.log').open('a') as f:
        f.write(line + '\n')


def start_meter():
    global segment, meter_proc
    segment += 1
    d = out / f'meter-{segment:02d}'
    d.mkdir()
    meter_proc = subprocess.Popen([PY, '-u', HERE / 'meter.py', d], stdout=open(d / 'meter.log', 'w'),
                                  stderr=subprocess.STDOUT)
    for _ in range(40):
        time.sleep(0.5)
        if (d / 'temp.csv').exists() and (d / 'zeus.csv').stat().st_size > 200:
            break
    (out / 'current_meter').write_text(str(d))
    log(f'meter segment {segment} started (pid {meter_proc.pid})')
    return d


def stop_meter():
    if meter_proc and meter_proc.poll() is None:
        (Path((out / 'current_meter').read_text().strip()) / 'stop').touch()
        try:
            meter_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            meter_proc.kill()


class Health:
    def __init__(self, d):
        self.smc = Tail(d / 'smc.csv', ['PDTR'], 60)
        self.zeus = Tail(d / 'zeus.csv', ['dram_mj', 'gpu_mj'], 15)
        self.temp = Tail(d / 'temp.csv', ['hottest_c'], 5)

    def problem(self):
        if meter_proc.poll() is not None:
            return f'meter exited with {meter_proc.returncode}'
        now = time.monotonic_ns()
        for name, t, limit in (('smc', self.smc, 2.5), ('zeus', self.zeus, 2.5), ('temp', self.temp, 3.5)):
            last = t.update().last()
            if last is None or now - last[0] > limit * 1e9:
                return f'{name} telemetry stale'
        if len(self.smc.rows) == 60 and len({r[1]['PDTR'] for r in self.smc.rows}) < 2:
            return 'PDTR stalled'
        if len(self.zeus.rows) == 15 and self.zeus.rows[0][1]['dram_mj'] == self.zeus.rows[-1][1]['dram_mj']:
            return 'DRAM counter stalled'
        return None


def disk_ok():
    return shutil.disk_usage(out).free > 3e9


def stopped():
    return (out / 'STOP').exists() or (out / 'STOP_NOW').exists()


def progress():
    return len(list(out.glob('records/*/*.json'))) + len(list(out.glob('part5/[0-9]*')))


def phase(script, status_file, fatal_meter, max_faults):
    """Run a worker until it exits 0. Returns 'done', 'stopped', 'fatal' or 'abandoned'.
    `faults` counts consecutive failures without new progress."""
    faults = 0
    meter_restarts = 0
    meter_dir = Path((out / 'current_meter').read_text().strip())
    while True:
        args = [PY, '-u', HERE / script, out] + ([meter_dir] if script == 'bench.py' else []) + \
               (['--smoke'] if SMOKE else [])
        worker = subprocess.Popen(args, stdout=open(out / f'{script}.out', 'a'), stderr=subprocess.STDOUT)
        log(f'{script} started (pid {worker.pid}), consecutive faults {faults}')
        done_before = progress()
        health = Health(meter_dir)
        reason = None
        time.sleep(3)
        while worker.poll() is None:
            time.sleep(1)
            if not disk_ok():
                reason = 'disk below 3 GB'
                break
            try:
                beat = json.loads((out / status_file).read_text())['heartbeat']
                if time.time() - beat > 240:
                    reason = 'worker heartbeat stale for 4 minutes'
                    break
            except (OSError, ValueError, KeyError):
                pass
            p = health.problem()
            if p:
                log(f'meter fault: {p}')
                if fatal_meter:
                    reason = p
                    break
                stop_meter()
                meter_restarts += 1
                if meter_restarts <= 20:
                    meter_dir = start_meter()
                    health = Health(meter_dir)
                else:
                    log('meter restart limit reached; Part 5 continues without telemetry')
                    health = None
            if health is None:
                health = type('NoMeter', (), {'problem': lambda self: None})()
        if worker.poll() is None:
            worker.terminate()
            try:
                worker.wait(timeout=15)
            except subprocess.TimeoutExpired:
                worker.kill()
                worker.wait()
        code = worker.returncode
        if reason == 'disk below 3 GB':
            log('STOPPING: disk below 3 GB')
            return 'fatal'
        if reason is None and code == 0:
            return 'done'
        if reason is None and code == 4:
            return 'stopped'
        if reason is None and code == 3:
            log(f'{script}: preflight failed, fatal')
            return 'fatal'
        if progress() > done_before:
            faults = 0
        faults += 1
        log(f'{script} fault #{faults} in a row: {reason or f"exit code {code}"}')
        if faults >= max_faults:
            return 'abandoned'
        if reason and fatal_meter:
            stop_meter()
            meter_dir = start_meter()
        time.sleep(10)


def main():
    out.mkdir(parents=True, exist_ok=True)
    if not (out / 'manifest.json').exists():
        atomic_json(out / 'manifest.json', dict(
            started=time.strftime('%Y-%m-%dT%H:%M:%S%z'), smoke=SMOKE,
            sources={n: sha256((HERE / n).read_bytes()).hexdigest() for n in SOURCES},
            plan='Parts 1-3: MATH-500 positions 1-100, BF16 / 4-bit / 8-bit weights (BF16 KV), interleaved '
                 'per question with rotating order. Part 4: 4-bit weights + 8-bit KV from the first token, '
                 'positions 1-20 then skip rule, then 21-100. Part 5: MATH train, 8 answers/question, 32k.',
            decoding='v1: one draw, temperature 0.6, top-p 0.95, top-k 20, 8,192 reasoning cap, forced '
                     '</think> + boxed prefix, 2,048 answer cap, batch 1 (Parts 1-4).',
            part4_rule='skip unless energy per sampled token is >=10% lower than plain 4-bit on BOTH PDTR and '
                       'Zeus over positions 1-20, AND correct count is no more than 2 below plain 4-bit, AND no '
                       'degenerate answer (<=16 distinct tokens in the last 512 sampled).',
            instrument_scope='PDTR: SMC internal DC power estimate (power-supply output), not wall power, not '
                             'independently calibrated. Zeus: CPU + GPU + DRAM + ANE counters (IOReport), not '
                             'total device energy. Never add them. Temperatures: hottest/mean SoC die sensor.',
            estimates='Per-phase energies and requests shorter than about 10 s are estimates: Zeus is '
                      '1 Hz and prorated, PDTR updates about once a second with unknown lag.',
            thermal='No forced cooldowns. Cool to 75 C if any sensor >= 90 C or macOS reports a thermal limit. '
                    'Temperature logged continuously for offline drift checks.'))
    log(f'supervisor start, smoke={SMOKE}')
    start_meter()
    try:
        if not (out / 'BENCH_DONE').exists() and not (out / 'BENCH_ABANDONED').exists():
            result = phase('bench.py', 'status.json', fatal_meter=True, max_faults=4)
            log(f'parts 1-4 result: {result}')
            if result in ('abandoned', 'fatal'):
                (out / 'BENCH_ABANDONED').write_text(result)
            if result == 'stopped' or not disk_ok():
                return
        if stopped():
            return
        result = phase('collect.py', 'collect_status.json', fatal_meter=False, max_faults=6)
        log(f'part 5 result: {result}')
    finally:
        stop_meter()
        log('supervisor exit')


if __name__ == '__main__':
    main()
