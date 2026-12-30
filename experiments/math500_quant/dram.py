"""Log cumulative IOReport energy once a second beside a run, mainly for DRAM, which powermetrics omits.
Clock is time.monotonic_ns, as in the trial files. Usage: dram.py OUTPUT.csv"""
import csv, sys, time
from energy import Counters

KEYS = ("CPU Energy", "GPU Energy", "DRAM", "DCS", "AMCC")
counters = Counters()
with open(sys.argv[1], "x", buffering=1, newline="") as f:
    out = csv.writer(f)
    out.writerow(["time_ns", *(k+" J" for k in KEYS)])
    while True:
        a, b, joules = counters.read()
        out.writerow([(a+b)//2, *(round(joules[k], 6) for k in KEYS)])
        time.sleep(1)
