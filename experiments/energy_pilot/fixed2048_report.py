"""Offline comparison for fixed2048.py: BF16 against one other arm. Usage: fixed2048_report.py OUT"""
import csv, json, sys
from pathlib import Path
from fixed_report import integrate, load_meter

NS, PAD, IDLE_W = 1_000_000_000, 5, 2.004          # idle: Experiment 5 repeat capture
SMC = {'pdtr': 'PDTR', 'pstr': 'PSTR', 'pd0r': 'PD0R', 'vd0r': 'VD0R', 'id0r': 'ID0R'}
ZEUS = {'cpu': 'cpu_total_mj', 'gpu': 'gpu_mj', 'dram': 'dram_mj', 'ane': 'ane_mj',
        'p_cluster': 'performance_cluster_mj', 'e_cluster': 'efficiency_cluster_mj',
        'gpu_sram': 'gpu_sram_mj'}
out = Path(sys.argv[1])
manifest = json.loads((out / 'manifest.json').read_text())
assert (out / 'COMPLETE').exists()
blocks = [json.loads((out / f'block-{i}.json').read_text())
          for i in range(1, len(manifest['schedule']) + 1)]
header = (out / 'models_zeus.csv').open().readline()
ZEUS = {k: v for k, v in ZEUS.items() if v in header}  # older runs lack the extra channels
smc = load_meter(out / 'models_smc.csv', SMC, 600_000_000)
for _, v in smc:
    v['vxi'] = v['vd0r'] * v['id0r']
zeus = load_meter(out / 'models_zeus.csv', ZEUS, 1_500_000_000, cumulative=True)
WATT_KEYS = ['pdtr', 'pstr', 'pd0r', 'vxi', 'zeus', *ZEUS]


def measure(a, b, shift=0.0):
    """Joules per channel in [a, b] plus mean volts and amps. The shift moves SMC only."""
    d = int(shift * NS)
    s = {k: v / 1000 for k, v in integrate(smc, a + d, b + d, 'SMC').items()}
    z = {k: v / 1000 for k, v in integrate(zeus, a, b, 'Zeus', cumulative=True).items()}
    sec = (b - a) / NS
    return dict(s, **z, zeus=z['cpu'] + z['gpu'] + z['dram'] + z['ane'],
                volts=s.pop('vd0r') / sec, amps=s.pop('id0r') / sec)


arms = sorted({b['arm'] for b in blocks})
assert 'bf16' in arms and len(arms) == 2
Q = next(a for a in arms if a != 'bf16')
requests = {a: {} for a in arms}
for b in blocks:
    for r in b['requests']:
        assert len(r['ids']) == manifest['tokens'] and r['position'] not in requests[b['arm']]
        requests[b['arm']][r['position']] = dict(r, m=measure(r['start_ns'], r['end_ns']), group=b['group'])
assert requests['bf16'].keys() == requests[Q].keys()
for p, r in requests['bf16'].items():
    assert (r['prompt_ids'], r['seed']) == (requests[Q][p]['prompt_ids'], requests[Q][p]['seed'])
positions = sorted(requests['bf16'])
n = len(positions) * manifest['tokens']


def tot(arm, key, ps=positions):
    return sum(requests[arm][p]['m'][key] for p in ps)


def saving(key, ps=positions):
    base = tot('bf16', key, ps)
    return 100 * (1 - tot(Q, key, ps) / base) if base else None


summary = dict(arms={}, other_arm=Q)
for arm, rows in requests.items():
    sec = sum(r['end_ns'] - r['start_ns'] for r in rows.values()) / NS
    cpu_s = sum(r.get('process_cpu_s', 0) for r in rows.values())
    summary['arms'][arm] = dict(
        seconds=sec, tokens_per_s=n / sec,
        prefill_seconds=sum(r['prefilled_ns'] - r['start_ns'] for r in rows.values()) / NS,
        mean_w={k: tot(arm, k) / sec for k in WATT_KEYS},
        j_per_request={k: tot(arm, k) / len(rows) for k in WATT_KEYS},
        mj_per_token={k: 1000 * tot(arm, k) / n for k in WATT_KEYS},
        mean_volts=sum(r['m']['volts'] * (r['end_ns'] - r['start_ns']) for r in rows.values()) / NS / sec,
        mean_amps=sum(r['m']['amps'] * (r['end_ns'] - r['start_ns']) for r in rows.values()) / NS / sec,
        process_cpu_s_per_token_ms=1000 * cpu_s / n, process_cpu_cores_busy=cpu_s / sec,
        cpu_w_per_busy_core=tot(arm, 'cpu') / cpu_s if cpu_s else None,
        pdtr_above_idle_w=tot(arm, 'pdtr') / sec - IDLE_W,
        zeus_share_of_pdtr_above_idle=(tot(arm, 'zeus') / sec) / (tot(arm, 'pdtr') / sec - IDLE_W),
        hit_stop_token=sum(bool(r['stop_positions']) for r in rows.values()))
summary['saving_pct'] = {k: saving(k) for k in WATT_KEYS}
summary['saving_pct_by_question'] = {k: {p: saving(k, [p]) for p in positions}
                                     for k in ('pdtr', 'zeus', 'cpu', 'gpu', 'dram')}


def block_saving(f):
    s = dict.fromkeys(arms, 0.0)
    for b in blocks:
        s[b['arm']] += f(b['requests'][0]['start_ns'], b['requests'][-1]['end_ns'])
    return 100 * (1 - s[Q] / s['bf16'])


summary['pdtr_saving_by_shift_s'] = {s: block_saving(lambda a, b, s=s: measure(a, b, s)['pdtr'])
                                     for s in (-1, -.5, 0, .5, 1, 1.5, 2)}
summary['pdtr_saving_padded_idle_subtracted'] = block_saving(
    lambda a, b: measure(a - PAD * NS, b + PAD * NS)['pdtr'] - IDLE_W * 2 * PAD)
summary['pdtr_saving_idle_subtracted'] = block_saving(
    lambda a, b: measure(a, b)['pdtr'] - IDLE_W * (b - a) / NS)

# One row per Zeus interval that lies wholly inside a request.
rows = []
for arm in arms:
    for p, r in requests[arm].items():
        for (l, x), (h, y) in zip(zeus, zeus[1:]):
            if l >= r['start_ns'] and h <= r['end_ns']:
                dt = (h - l) / NS
                row = dict(arm=arm, position=p, t_s=round((l - r['start_ns']) / NS, 2))
                row.update({f'{k}_w': round((y[k] - x[k]) / 1000 / dt, 3) for k in ZEUS})
                row.update({f'{k}_w': round(v / 1000 / dt, 3)
                            for k, v in integrate(smc, l, h, 'SMC').items() if k in ('pdtr', 'vxi')})
                rows.append(row)
with (out / 'timeseries.csv').open('w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
(out / 'summary.json').write_text(json.dumps(summary, indent=2))
print(json.dumps(summary, indent=1))
