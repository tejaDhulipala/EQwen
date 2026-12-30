"""Password-free replacement for powermetrics. Feeds real IOReport energy readings, in the
powermetrics plist format that power.py reads, to each run in turn.
Usage: feed.py SESSIONS WORK_FOLDER"""
import os, plistlib, sys, time
from datetime import datetime, timezone
from pathlib import Path
import Foundation as F
from energy import Counters, GpuActivity

STATES = ("Nominal", "Moderate", "Heavy", "Critical")
RAILS = {"cpu": "CPU Energy", "gpu": "GPU Energy", "ane": "ANE"}


class Feed:
    def __init__(self):
        self.energy, self.gpu = Counters(), GpuActivity()
        self.thermal = F.NSProcessInfo.processInfo()
        self.last = self.read()

    def read(self):
        a, b, joules = self.energy.read()
        off, total = self.gpu.read()
        # ANE appears as one or more channels depending on the chip.
        totals = {k: joules[name] if k != "ane" else sum(v for n, v in joules.items() if n.startswith("ANE"))
                  for k, name in RAILS.items()}
        return (a+b)//2, totals, off, total

    def sample(self):
        t0, e0, o0, r0 = self.last
        self.last = t1, e1, o1, r1 = self.read()
        dt, processor = t1-t0, {}
        for k in RAILS:
            mj = (e1[k]-e0[k])*1000
            if mj < 0:
                raise RuntimeError("Energy counter went backwards")
            processor[k+"_energy"], processor[k+"_power"] = mj, mj/dt*1e9
        gpu = {"idle_ratio": (o1-o0)/(r1-r0)} if r1 > r0 else {}
        return b"\0"+plistlib.dumps(dict(
            is_delta=True, elapsed_ns=dt, processor=processor, gpu=gpu, source="IOReport",
            timestamp=datetime.now(timezone.utc).replace(microsecond=0, tzinfo=None),
            thermal_pressure=STATES[self.thermal.thermalState()]))


def main(sessions, work):
    feed = Feed()
    probe = b""
    for _ in range(5):
        time.sleep(.06); probe += feed.sample()
    (work/"probe.plist").write_bytes(probe)
    for number in range(1, sessions+1):
        print(f"Waiting for run {number} of {sessions}", flush=True)
        while not (work/"power.fifo").exists():
            time.sleep(.1)
        fd = os.open(work/"power.fifo", os.O_WRONLY)
        os.write(fd, f"{time.monotonic_ns()}\n".encode())
        print(f"Measuring run {number}", flush=True)
        time.sleep(.4)  # power.py expects the stream to start after its marker, as powermetrics does
        feed.last = feed.read()
        try:
            while True:
                time.sleep(.06)
                data = memoryview(feed.sample())
                while data:
                    data = data[os.write(fd, data):]
        except BrokenPipeError:
            pass
        os.close(fd)
    print("All runs measured.", flush=True)


if __name__ == "__main__":
    main(int(sys.argv[1]), Path(sys.argv[2]))
