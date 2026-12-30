"""Live check of the power stream's clock alignment. No model, no benchmark questions.

Drives irregular GPU pulses with known uptime boundaries, then finds the time shift
at which the recorded GPU readings best match them. The runner gates every session
on the same check. To run it alone, start from the repository root
with meter.command waiting in Terminal.
"""
import json
from pathlib import Path
import random
import sys
import time

import mlx.core as mx
import numpy as np

from power import Meter, SECOND, now

WORK = Path(".work/math500")
LIMIT_MS = 75  # about one sample interval
MIN_R2 = .9
ON_W = 1.5


def pulses(count=16):
    rng = random.Random(0)
    a = mx.random.normal((1024, 1024))
    mx.eval(a @ a)
    out = []
    for _ in range(count):
        time.sleep(rng.uniform(.5, 1.1))
        start, end = now(), now() + int(rng.uniform(.5, 1.1)*SECOND)
        while now() < end:
            mx.eval(a @ a)
        mx.synchronize()
        out.append((start, now()))
    time.sleep(1)
    return out


def fit(rows, on, field, limit_ms=400):
    """Shift in ms that best explains a reading. Positive means it appears late."""
    s = np.array([r["start_ns"] for r in rows], float)
    e = np.array([r["end_ns"] for r in rows], float)
    y = np.array([r[field] for r in rows], float)
    shifts = np.arange(-limit_ms, limit_ms+1)
    r2 = []
    for ms in shifts:
        busy = sum(np.clip(np.minimum(e, b+ms*1e6)-np.maximum(s, a+ms*1e6), 0, None)
                   for a, b in on)/(e-s)
        r2.append(np.corrcoef(busy, y)[0, 1]**2)
    best = int(np.argmax(r2))
    return dict(shift_ms=int(shifts[best]), r2=float(r2[best]))


def assess(rows, on):
    """Test when the GPU is busy and when it draws power, not how much it draws.
    Under full load the GPU moves between roughly 2.5 W and 14 W by itself, so power
    is capped below its lowest active level before fitting."""
    rows = [dict(r, gpu_on=min(r["gpu_w"], ON_W)) for r in rows]
    util, power = fit(rows, on, "gpu_util_pct"), fit(rows, on, "gpu_on")
    passed = all(abs(f["shift_ms"]) <= LIMIT_MS and f["r2"] > MIN_R2 for f in (util, power))
    return dict(passed=passed, utilization=util, power_presence=power,
                limit_ms=LIMIT_MS, min_r2=MIN_R2, power_cap_w=ON_W, samples=len(rows))


def alignment(meter):
    first = now()
    on = pulses()
    last = now()
    meter.wait(last)
    rows = [r for r in list(meter.data) if r["end_ns"] > first and r["start_ns"] < last]
    return dict(assess(rows, on), start_ns=first, end_ns=last, pulses=on)


def main():
    out = WORK/f"meter_check_{time.strftime('%Y%m%dT%H%M%S')}"
    out.mkdir()
    meter = Meter(out/"telemetry", WORK/"power.fifo")
    try:
        meter.wait(now(), timeout=120)
        result = dict(alignment(meter), meter=meter.info)
    finally:
        meter.close()
    (out/"result.json").write_text(json.dumps(result, indent=1))
    print(json.dumps({k: v for k, v in result.items() if k not in ("pulses", "meter")}, indent=1))
    print("Saved", out)
    return 0 if result["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
