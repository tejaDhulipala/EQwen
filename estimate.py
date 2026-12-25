"""Extrapolate fixed decode work. Use elapsed seconds including prefill as a conservative proxy."""
import json, sys
from pathlib import Path
rows=[json.loads(line) for line in Path(sys.argv[1]).read_text().splitlines()]
base=next(r for r in rows if r["work"]=="prefix96" and r["batch"]==64)
print("batch off_acc off_J/q off_s prefix_J/q prefix_s tok/s ratio hours_per_1M 256x2k_min 1000x2k_hours")
for off,r in zip(rows[::2],rows[1::2]):
    assert off["batch"]==r["batch"] and r["tokens"]==6144
    speed=r["tokens"]/r["seconds"]
    print(r["batch"],*(round(x,4) for x in (off["accuracy"],off["jq"],off["seconds"],r["jq"],r["seconds"],speed,r["seconds"]/base["seconds"],1e6/speed/3600,256*2000/speed/60,1000*2000/speed/3600)))
