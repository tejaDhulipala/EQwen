"""Summarize Experiment 8 Parts 1-4 records. Read-only; run with the project venv or system python3."""
import json, sys, random, statistics as st
from pathlib import Path

O = Path(sys.argv[1])
arms = ["bf16", "q4", "q8", "q4kv8"]
idle = json.loads((O / "idle_start.json").read_text())
R = {}
for a in arms:
    d = O / "records" / a
    if d.exists():
        R[a] = {json.loads(p.read_text())["position"]: json.loads(p.read_text()) for p in sorted(d.glob("*.json"))}

def stats(recs):
    n = len(recs); c = sum(r["grade"]["correct"] for r in recs)
    tok = sum(len(r["result"]["sampled_ids"]) for r in recs)
    out = dict(n=n, correct=c, acc=c / n, tokens_mean=tok / n,
               forced=sum(bool(r["result"].get("forced")) or len(r["result"]["reasoning_ids"]) >= 8192 for r in recs),
               degenerate=sum(r["degenerate"] for r in recs),
               seconds_mean=sum(r["energy"]["seconds"] for r in recs) / n)
    for m in ["pdtr", "zeus_sum", "gpu_mj", "dram_mj", "cpu_total_mj"]:
        e = sum(r["energy"][m] for r in recs)
        out[m] = dict(J_per_q=e / n, mJ_per_tok=1000 * e / tok, J_per_correct=e / c if c else None)
    return out

def boot(pos, f, B=4000, seed=0):
    rng = random.Random(seed); v = []
    for _ in range(B):
        s = [rng.choice(pos) for _ in pos]; v.append(f(s))
    v.sort(); return v[int(.025 * B)], v[int(.975 * B)]

res = {"idle_start": idle, "arms": {}, "paired_vs_bf16": {}}
for a in R:
    res["arms"][a] = stats(list(R[a].values()))
for a in ["q4", "q8"]:
    pos = sorted(set(R["bf16"]) & set(R[a]))
    out = {"n": len(pos)}
    for m in ["pdtr", "zeus_sum"]:
        f = lambda s: 1 - sum(R[a][p]["energy"][m] for p in s) / sum(R["bf16"][p]["energy"][m] for p in s)
        ftok = lambda s: 1 - (sum(R[a][p]["energy"][m] for p in s) / sum(len(R[a][p]["result"]["sampled_ids"]) for p in s)) / (
            sum(R["bf16"][p]["energy"][m] for p in s) / sum(len(R["bf16"][p]["result"]["sampled_ids"]) for p in s))
        out[m] = dict(saving_per_q=f(pos), ci95=boot(pos, f), saving_per_tok=ftok(pos), ci95_tok=boot(pos, ftok))
    b = sum(R["bf16"][p]["grade"]["correct"] and not R[a][p]["grade"]["correct"] for p in pos)
    c = sum(R[a][p]["grade"]["correct"] and not R["bf16"][p]["grade"]["correct"] for p in pos)
    out["discordant"] = dict(bf16_only=b, arm_only=c)
    fa = lambda s: (sum(R[a][p]["grade"]["correct"] for p in s) - sum(R["bf16"][p]["grade"]["correct"] for p in s)) / len(s)
    out["acc_diff"] = dict(point=fa(pos), ci95=boot(pos, fa))
    res["paired_vs_bf16"][a] = out
print(json.dumps(res, indent=1, default=str))
