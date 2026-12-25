import json, time, sys, hashlib
from pathlib import Path
from score import parse

def prompt(r, mode):
    opt = "\n".join(f"{chr(65+i)}. {v}" for i,v in enumerate(r["options"]))
    if mode == "brief":
        return f"""{r['question']}
{opt}

Solve concisely in at most 150 words. End with the single uppercase letter of the correct option alone on the last line."""
    return f"{r['question']}\n{opt}\n\nSelect the correct option. Respond with only the single uppercase letter of the correct option."

def main(model, batch, *jobs):
    batch = int(batch)
    revision = hashlib.sha256(Path(__file__).read_bytes()+Path("score.py").read_bytes()).hexdigest()
    assert 1 <= batch <= 64
    from vllm import LLM, SamplingParams
    from vllm.config.reasoning import ReasoningConfig
    import pynvml as nv
    nv.nvmlInit()
    gpu = nv.nvmlDeviceGetHandleByIndex(0)
    def meter():
        return nv.nvmlDeviceGetTotalEnergyConsumption(gpu)
    llm = LLM(model="./"+model, dtype="bfloat16", max_model_len=36864, reasoning_config=ReasoningConfig(),
              max_num_seqs=batch, gpu_memory_utilization=.91, enable_prefix_caching=False,
              language_model_only=True, seed=20261225, generation_config="vllm")
    tok = llm.get_tokenizer()
    def run(rows, mode, limit):
        assert mode in {"off", "on", "brief", "budget", "cue"}
        thinking = mode in {"on", "budget", "cue"}
        budget = limit if mode == "budget" else None
        inputs = [tok.apply_chat_template([dict(role="user",content=prompt(r,mode))],
                      enable_thinking=thinking, tokenize=False,add_generation_prompt=True) for r in rows]
        close = tok.convert_tokens_to_ids("</think>")
        params = SamplingParams(stop_token_ids=[close] if mode == "cue" else None, temperature=1.0, top_p=.95, top_k=20, presence_penalty=1.5,
                                seed=20261225, thinking_token_budget=budget,
                                max_tokens=limit + (256 if budget else 0), skip_special_tokens=False,
                                logprobs=None)
        results = llm.generate(inputs, params, use_tqdm=True)
        if mode == "cue":
            # Explicit second prefill, charged to the method. Keep all first-pass tokens.
            letters = [tok.encode(chr(65+i), add_special_tokens=False) for i in range(10)]
            assert all(len(ids)==1 for ids in letters)
            cue = tok.encode(chr(10)*2 + "Answer:", add_special_tokens=False)
            prompts = []
            for res in results:
                ids = list(res.outputs[0].token_ids)
                if not ids or ids[-1] != close:
                    ids.append(close)
                prompts.append(dict(prompt_token_ids=list(res.prompt_token_ids)+ids+cue))
            readout = SamplingParams(temperature=1.0, top_p=.95, top_k=20, presence_penalty=1.5,
                                     seed=20261225, max_tokens=1, allowed_token_ids=[ids[0] for ids in letters])
            answers = llm.generate(prompts, readout, use_tqdm=True)
            return [dict(uuid=r["uuid"],answer=parse(ans.outputs[0].text,False),
                         tokens=len(res.outputs[0].token_ids)+len(ans.outputs[0].token_ids),
                         prompt_len=len(res.prompt_token_ids), second_prefill=len(ans.prompt_token_ids),
                         end="choice", think_end=len(res.outputs[0].token_ids),
                         capped=res.outputs[0].finish_reason=="length")
                    for r,res,ans in zip(rows,results,answers,strict=True)]
        output = []
        for r,res in zip(rows,results,strict=True):
            o=res.outputs[0]
            text=o.text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>")
            output.append(dict(uuid=r["uuid"],answer=parse(text,thinking,r["options"]), tokens=len(o.token_ids),
                               end=o.finish_reason, text=text, prompt_len=len(res.prompt_token_ids),
                               think_end=o.token_ids.index(tok.convert_tokens_to_ids("</think>"))
                               if "</think>" in text and tok.convert_tokens_to_ids("</think>") in o.token_ids else None))
        return output
    warm = [dict(question="What is 2+3?",options=["5","6"],uuid="warm")]*batch
    run(warm,"off",8)
    run(warm,"on",32)
    for job in jobs:
        split,mode,limit = job.split("-")
        assert split in {"screen","smoke","validation","final"}
        source = "screen" if split=="smoke" else split
        rows = list(map(json.loads,Path(source+".jsonl").read_text().splitlines()))
        if split=="smoke":
            rows = rows[:batch]
            assert len(rows)==batch
        else:
            check = Path(f"{model}-b{batch}-smoke-{mode}-{limit}.json")
            smoke = json.loads(check.read_text())
            assert smoke["n"]==batch and smoke["gpu"]==nv.nvmlDeviceGetUUID(gpu)
            assert smoke["revision"]==revision
            assert smoke["jq"]>0 and smoke["seconds"]>0
            if max(smoke["invalid"],smoke["truncated"]) > .2*batch:
                raise ValueError("Smoke test failures exceed 20%, inspect before scaling up")
        path = Path(f"{model}-b{batch}-{job}")
        assert not path.with_suffix(".json").exists()
        print("START",job,time.time(),flush=True)
        start=time.monotonic()
        a=meter()
        outputs=run(rows,mode,int(limit))
        b=meter()
        elapsed=time.monotonic()-start
        assert b>a
        n=len(rows)
        acc=sum(x["answer"]==r["answer_letter"] for x,r in zip(outputs,rows,strict=True))/n
        jq=(b-a)/1000/n
        metrics=dict(revision=revision,batch=batch,job=job,model=model,n=n,accuracy=acc,jq=jq,apj=acc/jq,seconds=elapsed,
                     gpu=nv.nvmlDeviceGetUUID(gpu),start_mj=a,end_mj=b,
                     invalid=sum(x["answer"] is None for x in outputs),
                     truncated=sum(x["end"]=="length" for x in outputs),
                     at_budget=sum(x["capped"] for x in outputs) if mode=="cue" else
                               sum((x["think_end"] or 0)>=int(limit)-2 for x in outputs) if mode=="budget" else None,
                     mean_tokens=sum(x["tokens"] for x in outputs)/n)
        path.with_suffix(".jsonl").write_text("".join(json.dumps(x)+"\n" for x in outputs))
        path.with_suffix(".json").write_text(json.dumps(metrics,indent=2)+"\n")
        print("DONE",metrics,flush=True)

if __name__=="__main__":
    main(*sys.argv[1:])
