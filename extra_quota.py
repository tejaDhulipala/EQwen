"""Incrementally measure ranks 129–192 of the prespecified ranking."""
import hashlib
import json
from pathlib import Path
import sys
import time
from cascade import POLICIES, QUOTA, load_model, read_rows, write_rows, revision
from bench import constrained_run, response_archive


def code_hash():
    return hashlib.sha256(revision().encode()+Path(__file__).read_bytes()).hexdigest()


def main(policies):
    import pynvml as nv
    nv.nvmlInit()
    gpu=nv.nvmlDeviceGetHandleByIndex(0)
    def meter():
        return nv.nvmlDeviceGetTotalEnergyConsumption(gpu)
    llm,tok,sampling=load_model(False,False)
    for policy in policies:
        assert policy in POLICIES
        front="bert" if policy=="bert" else "direct"
        rows=read_rows("screen.jsonl")
        assert len(rows)==256
        del rows[148]
        scores=read_rows(f"route2-{front}-screen255.jsonl")
        assert [r["uuid"] for r in rows] == [s["uuid"] for s in scores]
        previous=json.loads(Path(f"route2-selected_{policy}-screen255.json").read_text())
        assert previous["n"]==QUOTA and previous["gpu"]==nv.nvmlDeviceGetUUID(gpu)
        assert previous["revision"]==revision()
        label=f"route2-extra_{policy}-screen255"
        assert not Path(label+".json").exists() and llm.reset_prefix_cache()
        print("START",label,time.time(),flush=True)
        selected=[]
        with response_archive(label,selected,["reasoning","answer"],code_hash()) as capture:
            start=time.monotonic()
            a=meter()
            selected.extend(r for r,x in zip(rows,scores,strict=True)
                            if QUOTA<=x[policy+"_rank"]<192)
            assert len(selected)==64
            out=constrained_run(llm,tok,sampling,selected,"on",12288,capture)
            b=meter()
            elapsed=time.monotonic()-start
        assert b>a
        d=dict(stage="extra_"+policy,split="screen255",n=len(out),gpu=previous["gpu"],
               revision=code_hash(),start_mj=a,end_mj=b,seconds=elapsed,joules=(b-a)/1000,
               at_budget=sum(x["capped"] for x in out),
               early_stops=sum(x["reasoning_end"]=="early_stop" for x in out))
        write_rows(label+".jsonl",out)
        Path(label+".json").write_text(json.dumps(d,indent=2)+"\n")
        print("DONE",d,flush=True)


if __name__=="__main__":
    main(sys.argv[1:])
