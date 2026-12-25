"""Check measurements and paired routing diagnostics on development data only."""
import json, sys, statistics
from pathlib import Path

def read(p):
    return list(map(json.loads,Path(p).read_text().splitlines()))

def audit(path):
    p=Path(path)
    d=json.loads(p.read_text())
    split=d["job"].split("-")[0]
    assert split in {"screen","validation"}
    rows=read(f".work/data/{split}.jsonl")
    out=read(p.with_suffix(".jsonl"))
    assert len(rows)==len(out)==d["n"]
    assert [r["uuid"] for r in rows]==[o["uuid"] for o in out]
    correct=[o["answer"]==r["answer_letter"] for o,r in zip(out,rows)]
    assert statistics.mean(correct)==d["accuracy"]
    assert abs(d["jq"]*len(out)*1000-(d["end_mj"]-d["start_mj"]))<1e-4
    print(p.stem,d["accuracy"],d["jq"],d["apj"],d["invalid"],d["truncated"],
          "mean W", round(d["jq"]*len(out)/d["seconds"],1),"length deciles",statistics.quantiles([o["tokens"] for o in out],n=10))
    return d,out,correct

if __name__=="__main__":
    a,x,c=audit(sys.argv[1])
    b,y,e=audit(sys.argv[2])
    assert a["gpu"]==b["gpu"] and [o["uuid"] for o in x]==[o["uuid"] for o in y]
    print("Confidence bins, count and net additional correct answers from thinking")
    for low,high in zip([0,.5,.7,.85,.95,.99],[.5,.7,.85,.95,.99,1.01]):
        idx=[i for i,r in enumerate(x) if low<=r["conf"]<high]
        print(low,high,len(idx),sum(e[i]-c[i] for i in idx))
