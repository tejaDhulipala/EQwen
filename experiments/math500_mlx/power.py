"""Continuous telemetry on the uptime clock. The measurement process stays unprivileged.

Collector runs as a separate process. Inference holds the interpreter lock for up to
0.4 s at a time, which used to stall the reader and powermetrics behind it.
"""
from array import array
import bisect
from collections import deque
import csv
import ctypes
import gzip
import json
import math
import os
from pathlib import Path
import plistlib
import signal
import subprocess
import sys
import threading
import time
from datetime import timezone
from time import monotonic_ns as now

import Foundation as F
import numpy as np

STATES = ["nominal", "fair", "serious", "critical"]
RAILS = ("cpu", "gpu", "ane")
VALUES = ("cpu_w", "gpu_w", "ane_w", "gpu_mhz", "gpu_util_pct")
SECOND = 1_000_000_000
MAX_INTERVAL = 30*SECOND  # longer gaps make the energy too coarse to attribute, fatal
MAX_DELAY = 30*SECOND  # latest acceptable delivery of any one sample
MAX_DRIFT = 75_000_000  # allowed change in fastest delivery since the session's first window
DRIFT_SAMPLES = 900  # about a minute, so a busy spell is not mistaken for drift
ANCHOR_WIDTH = 50_000_000  # widest accepted bracket on the stream origin
ANCHOR_JITTER = 5_000_000  # meter may stamp a sample slightly after it ends
ANCHOR_SAMPLES = (40, 300)  # fewest samples before anchoring, most before giving up


class Thermal:
    def __init__(self, emit):
        self.emit = emit
        self.info = F.NSProcessInfo.processInfo()
        self.changes = [(now(), self.read())]
        self.center = F.NSNotificationCenter.defaultCenter()
        self.observer = self.center.addObserverForName_object_queue_usingBlock_(
            F.NSProcessInfoThermalStateDidChangeNotification, None, None, self.update)

    def read(self):
        return STATES[self.info.thermalState()]

    def update(self, note=None):
        value = self.read()
        last = self.changes[-1][1]
        if value != last:
            stamp = now()
            self.changes.append((stamp, value))
            self.emit("thermal_change", time_ns=stamp, old=last, new=value)
        return value

    def summary(self, start, end):
        events = list(self.changes)
        state = next(v for t, v in reversed(events) if t <= start)
        first = state
        durations = dict.fromkeys(STATES, 0.0)
        prev = start
        peak = STATES.index(state)
        for stamp, value in events:
            if start < stamp <= end:
                durations[state] += (stamp - prev) / SECOND
                peak = max(peak, STATES.index(value))
                prev, state = stamp, value
        durations[state] += (end - prev) / SECOND
        return dict(thermal_start=first, thermal_end=state, thermal_max=STATES[peak],
                    thermal_seconds=durations, thermal_flag=peak >= 2)

    def close(self):
        self.center.removeObserver_(self.observer)


def clock_check():
    lib = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
    lib.clock_gettime_nsec_np.restype = ctypes.c_uint64
    t0 = now()
    native = lib.clock_gettime_nsec_np(8)  # Darwin CLOCK_UPTIME_RAW
    t1 = now()
    if not t0 - 1000 <= native <= t1 + 1000:
        raise RuntimeError("CLOCK_UPTIME_RAW differs from Python monotonic clock")
    scale = (ctypes.c_uint32 * 2)()
    if lib.mach_timebase_info(ctypes.byref(scale)) != 0:
        raise RuntimeError("Mach timebase unavailable")
    return dict(implementation=time.get_clock_info("monotonic").implementation,
                bracket_ns=[t0, native, t1], mach_timebase=list(scale))


def parse(sample):
    p = sample["processor"]
    if not sample["is_delta"]:
        raise ValueError("expected interval data")
    watts = {k+"_w": float(p[k+"_power"]) / 1000 for k in RAILS}
    for k in RAILS:
        energy_mj = watts[k+"_w"] * sample["elapsed_ns"] / 1e6
        if abs(energy_mj - p[k+"_energy"]) > 0.05:
            raise ValueError(f"inconsistent {k} energy and power")
    gpu = sample.get("gpu", {})
    return dict(**watts, thermal=str(sample.get("thermal_pressure", sample.get("thermal", ""))),
                gpu_mhz=gpu["freq_hz"]/1e6 if "freq_hz" in gpu else None,
                gpu_util_pct=100*(1-gpu["idle_ratio"]) if "idle_ratio" in gpu else None)


class Collector:
    """Child process. Reads the FIFO, checks and aligns samples, and sends JSON lines."""
    def __init__(self, folder, fifo):
        self.folder, self.fifo = Path(folder), Path(fifo)
        self.info = clock_check()
        self.count = 0

    def send(self, **message):
        sys.stdout.write(json.dumps(message, allow_nan=False)+"\n")
        sys.stdout.flush()

    def run(self):
        try:
            # Opening blocks until meter.command connects.
            with self.fifo.open("rb", buffering=0) as src, \
                 gzip.open(self.folder/"raw_power.plist.gz", "xb", compresslevel=1) as raw, \
                 (self.folder/"power_samples.csv").open("x", buffering=1) as csvfile:
                self.fifo.unlink(missing_ok=True)
                self.lower = int(src.readline(32))
                if not now()-SECOND < self.lower <= now():
                    raise ValueError("Stale powermetrics launch marker")
                self.read_samples(src, raw, csvfile)
        except Exception as exc:
            self.send(error=repr(exc))

    def read_samples(self, src, raw, csvfile):
        buffer = b""
        elapsed = 0
        flushed = now()
        initial, ticks = [], []
        recent = deque(maxlen=DRIFT_SAMPLES)
        baseline = None
        writer = None
        while True:
            block = src.read(131072)
            received = now()
            wall_offset = time.time_ns() - now()
            if not block:
                raise EOFError("powermetrics stopped")
            buffer += block
            # A NUL precedes the next record. Waiting for it adds a whole interval.
            raw.write(block)
            if received-flushed > 5*SECOND:
                raw.flush()
                flushed = received
            while b"</plist>\n" in buffer:
                boundary = buffer.index(b"</plist>\n")+len(b"</plist>\n")
                payload, buffer = buffer[:boundary].lstrip(b"\x00"), buffer[boundary:]
                obj = plistlib.loads(payload.strip())
                dt = int(obj["elapsed_ns"])
                if not 0 < dt <= MAX_INTERVAL:
                    raise ValueError(f"invalid sample interval {dt}")
                elapsed += dt
                fields = parse(obj)
                if not all(math.isfinite(fields[k+"_w"]) and fields[k+"_w"] >= 0 for k in RAILS):
                    raise ValueError("invalid power")
                initial.append((received, elapsed, dt, fields))
                if writer is None:
                    # The plist date is the wall clock floored to a second.
                    second = int(obj["timestamp"].replace(tzinfo=timezone.utc).timestamp())
                    ticks.append(second*SECOND - wall_offset - elapsed)
                    if len(initial) < ANCHOR_SAMPLES[0]:
                        continue
                    origin = self.anchor(initial, ticks, obj)
                    if origin is None:
                        continue
                rows = []
                for receipt, offset, duration, values in initial:
                    end = origin + offset
                    lag = receipt - end
                    # One slow delivery only says the reader was busy. The energy and
                    # the sample's place on the timeline come from elapsed_ns. Drift
                    # would delay every sample, so test the fastest recent delivery.
                    recent.append(lag)
                    if lag < -MAX_DRIFT:
                        raise ValueError(f"clock drift, sample arrived {-lag} ns before it ended")
                    if lag > MAX_DELAY:
                        raise ValueError(f"power stream delivery delay {lag} ns")
                    if len(recent) == DRIFT_SAMPLES:
                        fastest = min(recent)
                        baseline = fastest if baseline is None else baseline
                        if abs(fastest-baseline) > MAX_DRIFT:
                            raise ValueError(f"clock drift, fastest delivery moved {fastest-baseline} ns")
                    row = dict(seq=self.count+len(rows), start_ns=end-duration, end_ns=end,
                               elapsed_ns=duration, receipt_ns=receipt, lag_ns=lag,
                               alignment=self.info["alignment"], **values)
                    if writer is None:
                        writer = csv.DictWriter(csvfile, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    rows.append(row)
                self.send(rows=rows, **({} if self.count else {"info": self.info}))
                self.count += len(rows)
                initial.clear()

    def anchor(self, initial, ticks, obj):
        """Bracket the uptime at which the first interval began.

        A sample cannot arrive before it ends, so each receipt gives an upper
        bound. Its date, floored to a second, gives a lower bound and a looser
        upper one. The bracket tightens as samples cross second boundaries.
        The launch marker precedes sudo and powermetrics startup, so it is only
        a sanity check. Returns None while more samples could still help.
        """
        receipt_upper = min(t-elapsed for t,elapsed,_,_ in initial)
        lower, upper = max(ticks), min(receipt_upper, min(ticks)+SECOND)
        width = upper-lower
        if width < -ANCHOR_JITTER or lower < self.lower:
            raise ValueError(f"Inconsistent uptime anchor, width {width} ns, "
                             f"after launch {lower-self.lower} ns")
        if width > ANCHOR_WIDTH:
            if len(initial) < ANCHOR_SAMPLES[1]:
                return None
            raise ValueError(f"Unverified uptime anchor, width {width} ns")
        origin = lower + width//2
        self.info.update(alignment="plist_second_ticks_to_min_receipt_midpoint",
                         bounds_ns=[lower,upper], origin_ns=origin,
                         receipt_upper_ns=receipt_upper, launch_marker_ns=self.lower,
                         startup_ns=origin-self.lower, anchor_samples=len(initial),
                         uncertainty_ns=(abs(width)+1)//2 + ANCHOR_JITTER, interval_field="elapsed_ns",
                         fields=sorted(obj), processor_fields=sorted(obj["processor"]),
                         gpu_fields=sorted(obj.get("gpu",{})),
                         units=dict(power="W converted from mW", time="ns", gpu_mhz="MHz",
                                    gpu_util_pct="percent"))
        return origin


class Samples:
    """Aligned samples in compact columns. A long session holds hundreds of thousands."""
    def __init__(self):
        self.columns = {k: array("q") for k in ("start_ns","elapsed_ns","lag_ns")}
        self.columns.update({k: array("d") for k in VALUES})
        self.columns["end_ns"] = array("q")  # updated last, so readers see whole rows

    def extend(self, rows):
        for key, column in self.columns.items():
            column.extend(array(column.typecode,
                                [math.nan if r[key] is None else r[key] for r in rows]))

    def __len__(self):
        return len(self.columns["end_ns"])

    def __iter__(self):
        for i in range(len(self)):
            yield {k: c[i] for k, c in self.columns.items()}

    def slice(self, i, j):
        # Slicing an array copies it, so the receiving thread can keep appending.
        return {k: np.array(c[i:j]) for k, c in self.columns.items()}


class Meter:
    """Parent side. Holds aligned samples and integrates them."""
    def __init__(self, folder, fifo):
        self.folder = folder
        self.fifo = fifo
        self.info = clock_check()
        self.data = Samples()
        self.ends = self.data.columns["end_ns"]
        self.error = None
        self.done = False
        self.folder.mkdir()
        fifo.unlink(missing_ok=True)  # left behind if an earlier runner was killed
        os.mkfifo(fifo, 0o600)
        self.child = subprocess.Popen([sys.executable, __file__, str(folder), str(fifo)],
                                      stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, text=True)
        self.thread = threading.Thread(target=self.receive, daemon=True)
        self.thread.start()

    def receive(self):
        try:
            for line in self.child.stdout:
                message = json.loads(line)
                if "error" in message:
                    self.error = message["error"]
                    return
                self.info.update(message.get("info", {}))
                # Publish the batch at once. Readers would mistake the oldest
                # startup sample for a stalled stream. Column end_ns goes last.
                self.data.extend(message.get("rows", []))
            if not self.done:
                self.error = "Power collector exited"
        except Exception as exc:
            if not self.done:
                self.error = repr(exc)

    def check(self):
        # Give this process a moment to drain samples the collector already has.
        grace = now() + SECOND
        while self.ends and not self.error and now() - self.ends[-1] > MAX_DELAY:
            if now() > grace:
                raise RuntimeError("Stalled power stream")
            time.sleep(.01)
        if self.error:
            raise RuntimeError("Meter failure: " + self.error)

    def wait(self, end, timeout=40):
        deadline = now() + timeout * SECOND
        while not self.ends or self.ends[-1] < end:
            self.check()
            if now() > deadline:
                raise TimeoutError("Power samples unavailable")
            time.sleep(.01)
        self.check()

    def close(self):
        self.done = True
        self.child.terminate()
        try:
            self.child.wait(5)
        except subprocess.TimeoutExpired:
            self.child.kill()
        self.thread.join(2)
        self.fifo.unlink(missing_ok=True)

    def measure(self, start, end):
        if end <= start:
            raise ValueError("nonpositive measurement window")
        self.wait(end)
        i = bisect.bisect_right(self.ends, start)
        j = bisect.bisect_left(self.ends, end)
        c = self.data.slice(i, j+1)
        ns = np.minimum(end, c["end_ns"]) - np.maximum(start, c["start_ns"])
        covered = int(ns.sum())
        if covered != end-start:
            raise ValueError("incomplete coverage")
        sums = {k: float((c[k]*ns).sum()) for k in VALUES}
        rails = {k+"_j": sums[k+"_w"]/SECOND for k in RAILS}
        gross = sum(rails.values())
        intervals = c["elapsed_ns"]
        return dict(valid=True, gross_j=gross, mean_w=gross*SECOND/covered,
                    duration_ns=covered, samples=len(ns), low_resolution=len(ns)<5,
                    first_seq=i, last_seq=j, coverage=1, **rails,
                    # Edge samples straddle the window, so they limit attribution.
                    max_interval_ns=int(intervals.max()),
                    edge_interval_ns=int(max(intervals[0], intervals[-1])),
                    **{k: None if math.isnan(v) else v/covered for k,v in sums.items()})


def collector():
    def stop(signum, frame):
        raise SystemExit(0)
    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, signal.SIG_IGN)  # the runner decides when to stop
    try:
        Collector(*sys.argv[1:]).run()
    except BrokenPipeError:
        os._exit(1)


if __name__ == "__main__":
    collector()
