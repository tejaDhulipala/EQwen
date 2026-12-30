"""Supervise the unscored paired run in one session with a continuous meter."""
import csv, sys, subprocess, time
from pathlib import Path
out=Path(sys.argv[1])
here=Path(__file__).resolve().parent
meter=subprocess.Popen([sys.executable,'-u',here/'meter.py',out,'models'])
def validate(seconds=3):
    if meter.poll() is not None:
        raise RuntimeError("Meter stopped")
    with open(out/'models_zeus.csv') as f:
        z=list(csv.DictReader(f))
    if not z or (time.monotonic_ns()-int(z[-1]['end_ns']))>seconds*1e9:
        raise RuntimeError("Stale Zeus readings")
    return z
try:
    time.sleep(5)
    z=validate()
    assert len(z)>=3 and int(z[-1]['cpu_total_mj'])>int(z[0]['cpu_total_mj'])
    for arm in ['bf16','q4']:
        start=validate()[-1]
        with subprocess.Popen([sys.executable,'-u',here/'infer.py',arm,out]) as arm_proc:
            try:
                while arm_proc.poll() is None:
                    time.sleep(1)
                    validate()
                if arm_proc.returncode:
                    raise RuntimeError(f'Inference failed on {arm}')
            finally:
                if arm_proc.poll() is None:
                    arm_proc.terminate()
        last=validate()[-1]
        for k in ['cpu_total_mj','gpu_mj','dram_mj']:
            if int(last[k])<=int(start[k]):
                raise RuntimeError(f'Frozen channel {k}')
finally:
    (out/'stop').touch()
    if meter.wait(timeout=8):
        raise RuntimeError('Meter failure')
