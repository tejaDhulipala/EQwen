"""Meter front ends and fresh selected reasoning batches. All per-row files are private."""
from pathlib import Path
from types import SimpleNamespace
import hashlib
import json
import math
import random
import sys
import time
from bench import constrained_run, response_archive, prompt

SEED = 20261225
POLICIES = ("margin", "bert", "random")
QUOTA = 128


def priorities(values):
    """Rank higher deferral scores first, breaking ties by original order."""
    if not all(math.isfinite(x) for x in values):
        raise ValueError("Nonfinite routing score")
    ranks = [0]*len(values)
    for rank, i in enumerate(sorted(range(len(values)), key=lambda j: -values[j])):
        ranks[i] = rank
    return ranks


def read_rows(path):
    return [json.loads(x) for x in Path(path).read_text().splitlines()]


def write_rows(path, rows):
    with Path(path).open("x") as f:
        for row in rows:
            print(json.dumps(row), file=f)


def revision():
    return hashlib.sha256(Path("bench.py").read_bytes()+Path(__file__).read_bytes()).hexdigest()


def load_model(bert, direct):
    if bert:
        import torch
        from transformers import AutoModelForSequenceClassification, AutoTokenizer
        model = AutoModelForSequenceClassification.from_pretrained("./router",
                    local_files_only=True, use_safetensors=True).to("cuda").eval()
        tokenizer = AutoTokenizer.from_pretrained("./router", local_files_only=True)
        @torch.inference_mode()
        def classify(rows):
            texts = [prompt(r, "off").rsplit("\n\n",1)[0] for r in rows]
            args = tokenizer(texts, return_tensors="pt", padding=True, truncation=True,
                             max_length=512).to("cuda")
            return model(**args).logits.float().softmax(-1).cpu().tolist()
        classify([{"question":"2+3?", "options":["4","5"]}]*64)
        return classify
    from vllm import LLM, SamplingParams
    from vllm.config.reasoning import ReasoningConfig
    llm = LLM(logprobs_mode="processed_logprobs" if direct else "raw_logprobs", model="./9B", dtype="bfloat16", max_model_len=36864, reasoning_config=ReasoningConfig(),
              max_num_seqs=64, gpu_memory_utilization=.91, enable_prefix_caching=True,
              language_model_only=True, seed=SEED, generation_config="vllm")
    tok = llm.get_tokenizer()
    warm = [dict(question="What is 2+3?",options=["5","6"],uuid="warm")]*64
    for mode, limit in [("off",1),("on",32)]:
        constrained_run(llm,tok,SamplingParams,warm,mode,limit)
    return llm,tok,SamplingParams


def run(stage, split, model, meter, gpu):
    rows = read_rows("screen.jsonl")
    assert len(rows)==256
    if split=="smoke":
        rows=rows[:64]
    elif split=="screen255":
        del rows[148]
    elif split=="item149":
        rows=rows[148:149]
    else:
        raise ValueError(split)
    thinking = stage.startswith("selected_")
    if thinking:
        assert split=="screen255"
        policy = stage.removeprefix("selected_")
        front = "bert" if policy=="bert" else "direct"
        routes = read_rows(f"route2-{front}-screen255.jsonl")
        assert [r["uuid"] for r in routes] == [r["uuid"] for r in rows]
        rows = [r for r,d in zip(rows,routes,strict=True) if d[policy+"_rank"] < QUOTA]
        assert len(rows)==QUOTA
        # Same constrained_run, engine, seed and prompt as the verified #9 full smoke.
        smoke = json.loads(Path("9B-single-b64-smoke-on-12288.json").read_text())
        assert smoke["gpu"]==gpu and smoke["invalid"]==0 and smoke["answer_tokens"]==64
        assert smoke["revision"]=="0728898d6217266a9050468035301f41a4bb0a0f80597e113451c4636797a134"
    if split!="smoke":
        for front in (["bert","direct"] if thinking else [stage]):
            smoke = json.loads(Path(f"route2-{front}-smoke.json").read_text())
            assert smoke["n"]==64 and smoke["joules"]>0 and smoke["gpu"]==gpu
            assert smoke["revision"]==revision()
    label = f"route2-{stage}-{split}"
    assert not Path(label+".json").exists()
    if stage!="bert":
        llm,tok,sampling=model
        if not llm.reset_prefix_cache():
            raise RuntimeError("Cache reset failed")
    outputs=[]
    stages = ["router"] if stage=="bert" else (["reasoning","answer"] if thinking else ["answer","confidence"])
    print("START",label,time.time(),flush=True)
    with response_archive(label,rows,stages,revision()) as save:
        start=time.monotonic()
        a=meter()
        for i in range(0,len(rows),64):
            batch=rows[i:i+64]
            if stage=="bert":
                scores=model(batch)
                save("router",batch,[SimpleNamespace(text=json.dumps(v),token_ids=[],
                     finish_reason="classified",stop_reason=None) for v in scores])
                for row,v in zip(batch,scores,strict=True):
                    assert len(v)==3 and abs(sum(v)-1)<1e-5
                    outputs.append(dict(uuid=row["uuid"],bert=v[0]))
            elif stage=="direct":
                margins=[]
                def capture(kind,items,generated):
                    raw=list(generated)
                    save(kind,items,raw)
                    save("confidence",items,[SimpleNamespace(
                        text=json.dumps({k:v.logprob for k,v in o.logprobs[0].items()}),
                        token_ids=[],finish_reason="scored",stop_reason=None) for o in raw])
                    for out in raw:
                        values=sorted((v.logprob for v in out.logprobs[0].values()), reverse=True)
                        # Smaller top-two gaps are higher priority for escalation.
                        margins.append(values[1]-values[0])
                answers=constrained_run(llm,tok,lambda **kw:sampling(logprobs=2,**kw),
                                        batch,"off",1,capture)
                for out,margin in zip(answers,margins,strict=True):
                    out["margin"]=margin
                    outputs.append(out)
            else:
                outputs.extend(constrained_run(llm,tok,sampling,batch,"on",12288,save))
        if stage=="direct":
            rng=random.Random(SEED)
            if split=="item149":
                for _ in range(255):
                    rng.random()
            for out in outputs:
                out["random"]=rng.random()
        for key in (["bert"] if stage=="bert" else ["margin","random"] if stage=="direct" else []):
            ranks=priorities([o[key] for o in outputs])
            for o,rank in zip(outputs,ranks,strict=True):
                o[key+"_rank"]=rank
                o[key+"_defer"]=rank<QUOTA
        b=meter()
        while b==a and time.monotonic()-start < 1:
            time.sleep(.005)
            b=meter()
        elapsed=time.monotonic()-start
    assert b>a and [o["uuid"] for o in outputs]==[r["uuid"] for r in rows]
    if stage!="bert":
        assert all(o["answer_tokens"]==1 and o["answer"] in "ABCDEFGHIJ"[:len(r["options"])]
                   for r,o in zip(rows,outputs,strict=True))
    d=dict(stage=stage,split=split,n=len(rows),gpu=gpu,revision=revision(),start_mj=a,end_mj=b,
           seconds=elapsed,joules=(b-a)/1000,at_budget=sum(o.get("capped",False) for o in outputs),
           early_stops=sum(o.get("reasoning_end")=="early_stop" for o in outputs))
    write_rows(label+".jsonl",outputs)
    Path(label+".json").write_text(json.dumps(d,indent=2)+"\n")
    print("DONE",d,flush=True)


def main(jobs):
    import pynvml as nv
    nv.nvmlInit()
    gpu=nv.nvmlDeviceGetHandleByIndex(0)
    classifiers = [j.startswith("bert:") and j!="bert:think" for j in jobs]
    assert len(set(classifiers))==1
    model=load_model(classifiers[0],jobs[0].startswith("direct:"))
    for job in jobs:
        name,split=job.split(":")
        if split=="think":
            assert name in POLICIES
            run("selected_"+name,"screen255",model,lambda:nv.nvmlDeviceGetTotalEnergyConsumption(gpu),
                nv.nvmlDeviceGetUUID(gpu))
        else:
            assert name in ("bert","direct")
            run(name,split,model,lambda:nv.nvmlDeviceGetTotalEnergyConsumption(gpu),
                nv.nvmlDeviceGetUUID(gpu))


if __name__=="__main__":
    main(sys.argv[1:])
