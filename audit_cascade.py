"""Local audit and fixed-outcome replay. Never writes prompts, labels or individual predictions."""
from pathlib import Path
from math import comb, isclose
import json
import random
import gzip
import sys
from cascade import read_rows, revision, priorities, POLICIES, QUOTA, SEED
from collect_responses import verify
from extra_quota import code_hash

ROOT = Path(".work")


def random_tail(gains, losses, ties, n, target):
    ways = 0
    for g in range(min(n, gains)+1):
        for l in range(min(n-g, losses)+1):
            if g-l >= target and n-g-l <= ties:
                ways += comb(gains,g)*comb(losses,l)*comb(ties,n-g-l)
    return ways / comb(gains+losses+ties,n)


def check(stage, split, rows):
    name = f"route2-{stage}-{split}"
    data = read_rows(ROOT/(name+".jsonl"))
    d = json.loads((ROOT/(name+".json")).read_text())
    assert d["n"] == len(rows) and d["revision"] == (code_hash() if stage.startswith("extra_") else revision())
    assert d["stage"] == stage and d["split"] == split
    assert d["gpu"] == "GPU-2fe3b69a-d472-5a7c-18a1-ee30848142e9"
    assert d["end_mj"] > d["start_mj"] and d["seconds"]>0
    assert isclose(d["joules"], (d["end_mj"]-d["start_mj"])/1000)
    assert [r["uuid"] for r in rows] == [x["uuid"] for x in data]
    infos = [json.loads(p.read_text()) for p in (ROOT/"responses").glob("*-"+name+".jsonl.meta")]
    info, = [v for v in infos if v["complete"] and v["revision"]==d["revision"]]
    archive = ROOT/"responses"/info["file"]
    verify(archive,info)
    with gzip.open(archive,"rt") as f:
        traces={(x["uuid"],x["stage"]):x for x in map(json.loads,f)}
    rng=random.Random(SEED)
    if split=="item149":
        for _ in range(255):
            rng.random()
    for r,x in zip(rows,data,strict=True):
        uid=r["uuid"]
        if stage=="bert":
            p=json.loads(traces[uid,"router"]["text"])
            assert len(p)==3 and abs(sum(p)-1)<1e-5 and p[0]==x["bert"]
            continue
        a=traces[uid,"answer"]
        assert a["text"]==x["answer"] and a["token_ids"]==[ord(x["answer"])-33]
        assert x["answer"] in "ABCDEFGHIJ"[:len(r["options"])]
        if stage=="direct":
            scores=json.loads(traces[uid,"confidence"]["text"])
            top=sorted(scores.values(),reverse=True)
            assert top[0]==scores[str(a["token_ids"][0])]
            assert isclose(top[1]-top[0],x["margin"]) and x["random"]==rng.random()
        else:
            trace=traces[uid,"reasoning"]
            ids=trace["token_ids"]
            assert len(ids)<=12288 and 248069 not in ids[:-1]
            end="natural" if ids[-1:]==[248069] else "capped" if trace["finish_reason"]=="length" else "early_stop"
            assert end==x["reasoning_end"] and (end!="capped" or len(ids)==12288)
    for key in (["bert"] if stage=="bert" else ["random","margin"] if stage=="direct" else []):
        assert [o[key+"_rank"] for o in data]==priorities([o[key] for o in data])
    print(name,len(data),"verified",round(d["seconds"],4),"s",d["joules"],"J",d["at_budget"],"caps")
    return d,data


def metrics(n,k,j):
    return dict(n=n,correct=k,accuracy=k/n,jq=j/n,apj=k/j)


def combine(rows, direct, selected, late):
    assert {r["uuid"] for r,s in zip(rows,selected,strict=True) if s}==set(late)
    candidates=[late[r["uuid"]] if flag else d for r,d,flag in zip(rows,direct,selected,strict=True)]
    correct=[int(c["answer"]==r["answer_letter"]) for c,r in zip(candidates,rows,strict=True)]
    changes=[k-int(d["answer"]==r["answer_letter"]) for k,d,r in zip(correct,direct,rows,strict=True)]
    return dict(correct=sum(correct),gained=changes.count(1),lost=changes.count(-1),
                at_budget=sum(c["capped"] for c in candidates),
                early_stops=sum(c["reasoning_end"]=="early_stop" for c in candidates),
                invalid=0,escalations=sum(selected))


def audit(mode, policies=POLICIES):
    all_rows=read_rows(ROOT/"data/screen.jsonl")
    assert len(all_rows)==256
    if mode=="smoke":
        for stage in ["bert","direct"]:
            _,o=check(stage,"smoke",all_rows[:64])
            if stage=="direct":
                print("Direct correct",sum(x["answer"]==r["answer_letter"] for x,r in zip(o,all_rows)))
        return
    rows=all_rows[:148]+all_rows[149:]
    direct,d=check("direct","screen255",rows)
    bert,b=check("bert","screen255",rows)
    extra_direct,xd=check("direct","item149",all_rows[148:149])
    extra_bert,xb=check("bert","item149",all_rows[148:149])
    base=ROOT/"9B-single-b64-screen255-on-12288"
    summary=json.loads(base.with_suffix(".json").read_text())
    assert summary["gpu"]==direct["gpu"]
    thinking=read_rows(base.with_suffix(".jsonl"))
    assert [x["uuid"] for x in thinking]==[r["uuid"] for r in rows]
    extra=ROOT/"9B-single-b64-item149-on-12288"
    extra_j=json.loads(extra.with_suffix(".json").read_text())["jq"]
    extra_answer=read_rows(extra.with_suffix(".jsonl"))[0]
    assert extra_answer["uuid"]==all_rows[148]["uuid"]
    deltas=[int(t["answer"]==r["answer_letter"])-int(o["answer"]==r["answer_letter"])
            for t,o,r in zip(thinking,d,rows,strict=True)]
    out=dict(direct=direct,bert=bert,extra_direct=extra_direct,extra_bert=extra_bert,
             direct_correct=sum(o["answer"]==r["answer_letter"] for o,r in zip(d,rows)),
             gains=deltas.count(1),losses=deltas.count(-1),policies={})
    for policy in policies:
        assert policy in POLICIES
        costs=direct["joules"]+(bert["joules"] if policy=="bert" else 0)
        xcosts=extra_direct["joules"]+(extra_bert["joules"] if policy=="bert" else 0)
        scores,xscores=(b,xb) if policy=="bert" else (d,xd)
        for k in ([64,128,192] if mode=="replay" else [192] if mode=="extra" else [QUOTA]):
            selected=[v[policy+"_rank"]<k for v in scores]
            assert sum(selected)==k
            picks=[r for r,s in zip(rows,selected) if s]
            if mode=="replay":
                late=[t for t,s in zip(thinking,selected) if s]
                j=costs+k*summary["jq"]
                m=dict(energy="estimated")
            else:
                first=[r for r,s in zip(rows,scores) if s[policy+"_rank"]<QUOTA]
                record,late=check("selected_"+policy,"screen255",first)
                j=costs+record["joules"]
                m=dict(energy="measured",reasoning=record)
                if mode=="extra":
                    last=[r for r,s in zip(rows,scores) if QUOTA<=s[policy+"_rank"]<k]
                    extra,more=check("extra_"+policy,"screen255",last)
                    j+=extra["joules"]
                    late+=more
                    m["additional_reasoning"]=extra
            m.update(combine(rows,d,selected,{t["uuid"]:t for t in late}))
            m.update(metrics(255,m["correct"],j))
            if mode=="replay":
                m["random_upper_tail"]=random_tail(deltas.count(1),deltas.count(-1),deltas.count(0),
                                                   k,m["gained"]-m["lost"])
            cutoff=min(v[policy] for v,s in zip(scores,selected) if s)
            use_late=xscores[0][policy]>cutoff
            x=extra_answer if use_late else xd[0]
            m["full"]=metrics(256,m["correct"]+int(x["answer"]==all_rows[148]["answer_letter"]),
                              j+xcosts+(extra_j if use_late else 0))
            m["full"]["escalations"]=k+int(use_late)
            m["full"]["at_budget"]=m["at_budget"]+int(x["capped"])
            out["policies"][f"{policy}-{k}"]=m
            print(policy,k,m["correct"],m["gained"],m["lost"],m["jq"],m["apj"],m.get("random_upper_tail"))
    (ROOT/f"cascade-{mode}.json").write_text(json.dumps(out,indent=2)+"\n")


if __name__=="__main__":
    assert sys.argv[1] in ("smoke","replay","measured","extra")
    audit(sys.argv[1],sys.argv[2:] or POLICIES)
