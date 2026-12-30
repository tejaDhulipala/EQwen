"""Continuous telemetry until OUT/stop exists. Run: meter.py OUT

smc.csv   10 Hz: PDTR (internal DC power estimate), PSTR, PD0R, VD0R, ID0R. Not wall power.
zeus.csv   1 Hz: cumulative mJ from zeus-apple-silicon: CPU total, GPU, DRAM, ANE, P cluster,
                 E cluster, GPU SRAM. Component counters, not total device energy.
temp.csv   1 Hz: hottest and mean SoC die sensor (Tp*, Te*, Tg* with plausible readings), fan RPM.
Every row carries monotonic_ns start/end of its read. Exits non-zero on any invalid sample.
"""
import csv, ctypes as c, math, struct, sys, time
from pathlib import Path

sys.path.insert(0, str(Path('.work/energy-zeus').resolve()))
from zeus_apple_silicon import AppleEnergyMonitor

io = c.CDLL('/System/Library/Frameworks/IOKit.framework/IOKit')
io.IOServiceMatching.restype = c.c_void_p
service = io.IOServiceGetMatchingService(0, c.c_void_p(io.IOServiceMatching(b'AppleSMC')))
conn = c.c_uint32()
if io.IOServiceOpen(service, c.c_uint32.in_dll(c.CDLL(None), 'mach_task_self_'), 0, c.byref(conn)):
    raise SystemExit('SMC access failed')


def call(key, op, size=0, index=None):
    src, dst = c.create_string_buffer(80), c.create_string_buffer(80)
    if key:
        src[:4] = key.encode()[::-1]
    if index is not None:
        struct.pack_into('<I', src, 44, index)
    src[42] = op
    struct.pack_into('<I', src, 28, size)
    n = c.c_size_t(80)
    kr = io.IOConnectCallStructMethod(conn, 2, src, c.c_size_t(80), dst, c.byref(n))
    return None if kr or dst.raw[40] else dst.raw


def is_float(key):
    info = call(key, 9)
    return bool(info) and struct.unpack_from('<I', info, 28)[0] == 4 and info[32:36][::-1] == b'flt '


def value(key):
    raw = call(key, 5, 4)
    return struct.unpack_from('<f', raw, 48)[0] if raw else None


POWER = ['PDTR', 'PSTR', 'PD0R', 'VD0R', 'ID0R']
assert all(is_float(k) for k in POWER), 'missing SMC power keys'
count = struct.unpack_from('>I', call('#KEY', 5, 4), 48)[0]
temps = []
for i in range(count):
    raw = call(None, 8, index=i)
    key = raw[0:4][::-1].decode('latin1') if raw else ''
    if key[:2] in ('Tp', 'Te', 'Tg') and is_float(key) and 10 < (value(key) or 0) < 110:
        temps.append(key)
assert len(temps) >= 20, f'too few SoC temperature sensors: {temps}'
fans = [k for k in ('F0Ac', 'F1Ac') if is_float(k)]
FIELDS = ['cpu_total_mj', 'gpu_mj', 'dram_mj', 'ane_mj', 'performance_cluster_mj',
          'efficiency_cluster_mj', 'gpu_sram_mj']

out = Path(sys.argv[1])
monitor = AppleEnergyMonitor()
clock = time.monotonic_ns
previous = None


def zeus_row():
    global previous
    a = clock()
    m = monitor.get_cumulative_energy()
    b = clock()
    z = [sum(v) if isinstance(v := getattr(m, k), list) else v for k in FIELDS]
    if any(x is None or not math.isfinite(x) or x < 0 for x in z):
        raise RuntimeError(f'invalid Zeus channels {z}')
    if previous and any(y < x for x, y in zip(previous, z)):
        raise RuntimeError('Zeus counter decreased')
    previous = z
    return [a, b, *z]


with open(out / 'smc.csv', 'x', buffering=1) as fs, open(out / 'zeus.csv', 'x', buffering=1) as fz, \
        open(out / 'temp.csv', 'x', buffering=1) as ft:
    ws, wz, wt = csv.writer(fs), csv.writer(fz), csv.writer(ft)
    ws.writerow(['start_ns', 'end_ns', *POWER])
    wz.writerow(['start_ns', 'end_ns', *FIELDS])
    wt.writerow(['start_ns', 'end_ns', 'hottest_c', 'hottest_key', 'mean_c', *fans])
    (out / 'temp_sensors.txt').write_text(' '.join(temps) + '\n')
    start, i = clock(), 0
    print('meter running', len(temps), 'temperature sensors, fans', fans, flush=True)
    while not (out / 'stop').exists():
        due = start + i * 100_000_000
        time.sleep(max(0, (due - clock()) / 1e9))
        a = clock()
        watts = [value(k) for k in POWER]
        b = clock()
        if any(w is None or not math.isfinite(w) for w in watts) or not 0 < watts[0] < 180:
            raise RuntimeError(f'bad SMC sample {watts}')
        if b - due > 2_000_000_000:
            # Fell far behind (e.g. a stall): restart the schedule instead of bursting.
            start, i = clock(), 0
        ws.writerow([a, b, *[round(w, 5) for w in watts]])
        if i % 10 == 0:
            wz.writerow(zeus_row())
            a = clock()
            readings = {k: value(k) for k in temps}
            readings = {k: v for k, v in readings.items() if v is not None and 10 < v < 130}
            fan = [round(value(k) or 0, 1) for k in fans]
            b = clock()
            hot = max(readings, key=readings.get)
            wt.writerow([a, b, round(readings[hot], 2), hot,
                         round(sum(readings.values()) / len(readings), 2), *fan])
        i += 1
    print('meter stopped', flush=True)
