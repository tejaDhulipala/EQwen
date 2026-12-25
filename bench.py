import json, time, sys, hashlib
from pathlib import Path
from contextlib import contextmanager
import gzip

THINK_INSTRUCTION = r"Reason carefully. Give one final answer in \boxed{...}."
ANSWER_CUE = "\n\n" + r"The final answer is \boxed{"

def prompt(r, mode):
    opt = "\n".join(f"{chr(65+i)}. {v}" for i,v in enumerate(r["options"]))
    instruction = (THINK_INSTRUCTION if mode == "on" else
                   "Select the correct option. Respond with only the single uppercase letter of the correct option.")
    return f"{r['question']}\n{opt}\n\n{instruction}"

def letter_ids(tokenizer, count):
    if not 2 <= count <= 10:
        raise ValueError("Expected 2 to 10 options")
    ids = []
    for letter in "ABCDEFGHIJ"[:count]:
        tokens = tokenizer.encode(letter, add_special_tokens=False)
        if len(tokens) != 1 or tokenizer.decode(tokens) != letter or tokens[0] in ids:
            raise ValueError(f"{letter} needs a unique single token")
        ids.append(tokens[0])
    return ids


@contextmanager
def response_archive(label, rows, stages, revision, root=Path(".work/responses")):
    """Keep raw outputs even on validation failure. Serialize outside the meter."""
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = root / f"{time.time_ns()}-{label}.jsonl.gz"
    records = []
    def capture(stage, items, outputs):
        for row, out in zip(items, outputs, strict=True):
            records.append((row["uuid"], stage, out))

    complete = False
    try:
        yield capture
        complete = True
    finally:
        with gzip.open(path, "xt", encoding="utf-8") as f:
            for uid, stage, out in records:
                print(json.dumps(dict(uuid=uid, stage=stage, text=out.text,
                                      token_ids=list(out.token_ids), finish_reason=out.finish_reason,
                                      stop_reason=out.stop_reason), ensure_ascii=False), file=f)
        info = dict(file=path.name, sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                    revision=revision, stages=stages, questions=len(rows), records=len(records),
                    complete=complete and len(records)==len(rows)*len(stages))
        path.with_suffix(".meta").write_text(json.dumps(info)+chr(10))
        print("RESPONSES", info, flush=True)


def answer_format(tok, count, thinking):
    """Split the cue and valid choices at an actual tokenizer boundary."""
    letters = list("ABCDEFGHIJ"[:count])
    bare = letter_ids(tok, count)
    if not thinking:
        return [], letters, bare

    cue = tok.encode(ANSWER_CUE, add_special_tokens=False)
    for letter, token in zip(letters, bare, strict=True):
        text = ANSWER_CUE + letter
        if (tok.encode(text, add_special_tokens=False) != cue + [token]
                or tok.decode(cue + [token]) != text):
            raise ValueError(f"Invalid one-token answer boundary for {letter}")
    return cue, letters, bare


def close_reasoning(out, close, eos):
    """Return a repaired copy for prefill, leaving archived output untouched."""
    ids = list(out.token_ids)
    if close in ids[:-1]:
        raise ValueError("Reasoning continued past closing delimiter")
    if ids and ids[-1] == close:
        return ids, "natural"
    if out.finish_reason not in ("stop", "length"):
        raise ValueError(f"Unexpected reasoning termination: {out.finish_reason}")
    if ids and ids[-1] == eos:
        ids.pop()
    if not ids or ids[-1] != close:
        ids.append(close)
    return ids, "capped" if out.finish_reason == "length" else "early_stop"


def structured_choice(choices):
    from vllm.sampling_params import StructuredOutputsParams
    return StructuredOutputsParams(choice=choices)


def constrained_run(llm, tok, sampling, rows, mode, limit, capture=None):
    if mode not in {"on", "off"} or limit < 1 or (mode == "off" and limit != 1):
        raise ValueError("Use off-1 or on-N with a positive reasoning budget")
    counts = [len(r["options"]) for r in rows]
    formats = {n: answer_format(tok, n, mode=="on") for n in set(counts)}
    inputs = [tok.apply_chat_template([dict(role="user", content=prompt(r, mode))],
              enable_thinking=mode=="on", tokenize=False, add_generation_prompt=True) for r in rows]
    lengths = [0] * len(rows)
    endings = ["off"] * len(rows)
    if mode == "on":
        close = tok.convert_tokens_to_ids("</think>")
        if tok.encode("</think>", add_special_tokens=False) != [close]:
            raise ValueError("Expected one thinking delimiter token")
        params = sampling(temperature=1.0, top_p=.95, top_k=20, presence_penalty=1.5,
                          seed=20261225, max_tokens=limit, stop_token_ids=[close])
        traces = llm.generate(inputs, params, use_tqdm=True)
        if capture:
            capture("reasoning", rows, (res.outputs[0] for res in traces))
        inputs = []
        for i, res in enumerate(traces):
            out = res.outputs[0]
            lengths[i] = len(out.token_ids)
            ids, endings[i] = close_reasoning(out, close, tok.eos_token_id)
            cue = formats[counts[i]][0]
            inputs.append(dict(prompt_token_ids=list(res.prompt_token_ids)+ids+cue))

    # Restrict both the grammar and the token IDs to complete choices.
    def choice_params(count):
        _, choices, allowed = formats[count]
        return sampling(temperature=0.0, presence_penalty=0.0, frequency_penalty=0.0,
                        repetition_penalty=1.0, max_tokens=1, allowed_token_ids=allowed,
                        structured_outputs=structured_choice(choices))

    params = (choice_params(counts[0]) if len(formats) == 1 else
              [choice_params(count) for count in counts])
    results = llm.generate(inputs, params, use_tqdm=True)
    if capture:
        capture("answer", rows, (res.outputs[0] for res in results))
    output = []
    for i, (r, res) in enumerate(zip(rows, results, strict=True)):
        ids = list(res.outputs[0].token_ids)
        allowed = formats[counts[i]][2]
        if len(ids) != 1 or ids[0] not in allowed:
            raise ValueError("Expected one valid option token")
        output.append(dict(uuid=r["uuid"], answer=tok.decode(ids), tokens=lengths[i]+1,
                           answer_tokens=1, capped=endings[i]=="capped", reasoning_end=endings[i],
                           answer_prefill=len(res.prompt_token_ids),
                           answer_cached_tokens=getattr(res, "num_cached_tokens", None)))
    return output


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
              max_num_seqs=batch, gpu_memory_utilization=.91, enable_prefix_caching=True,
              language_model_only=True, seed=20261225, generation_config="vllm")
    tok = llm.get_tokenizer()
    def run(rows, mode, limit, capture=None):
        # Read out each batch while its reasoning prefixes are still recent.
        outputs = []
        for i in range(0, len(rows), batch):
            outputs.extend(constrained_run(llm, tok, SamplingParams, rows[i:i+batch],
                                           mode, limit, capture))
        return outputs
    warm = [dict(question="What is 2+3?",options=["5","6"],uuid="warm")]*batch
    run(warm,"off",1)
    run(warm,"on",32)
    for job in jobs:
        split,mode,limit = job.split("-")
        assert split in {"screen","screen255","item149","smoke","validation","local8","final"}
        source = "screen" if split in {"smoke","screen255","item149"} else split
        rows = list(map(json.loads,Path(source+".jsonl").read_text().splitlines()))
        if split=="local8":
            assert batch==1 and len(rows)==8 and len({r["uuid"] for r in rows})==8
            assert hashlib.sha256(Path("local8.jsonl").read_bytes()).hexdigest() == (
                "dd33d8bfe76fbf631ce7c3b6cf1207ff202364b889fd4c46f0c34a337ccb7eaf")
        if split=="screen255":
            assert len(rows)==256
            del rows[148]
        if split=="item149":
            assert len(rows)==256
            rows = rows[148:149]
        if split=="smoke":
            rows = rows[:batch]
            assert len(rows)==batch
        else:
            check = Path(f"{model}-single-b{batch}-smoke-{mode}-{limit}.json")
            smoke = json.loads(check.read_text())
            assert smoke["n"]==batch and smoke["gpu"]==nv.nvmlDeviceGetUUID(gpu)
            assert smoke["revision"]==revision
            assert smoke["jq"]>0 and smoke["seconds"]>0
            if max(smoke["invalid"],smoke["truncated"]) or smoke["answer_tokens"] != batch:
                raise ValueError("Smoke requires one valid letter per question")
        path = Path(f"{model}-single-b{batch}-{job}")
        assert not path.with_suffix(".json").exists()
        if not llm.reset_prefix_cache():
            raise RuntimeError("Could not isolate the job from earlier prefix cache entries")
        print("START",job,time.time(),flush=True)
        stages = ["reasoning", "answer"] if mode=="on" else ["answer"]
        with response_archive(path.name, rows, stages, revision) as capture:
            start=time.monotonic()
            a=meter()
            outputs=run(rows,mode,int(limit),capture)
            b=meter()
            elapsed=time.monotonic()-start
        assert b>a
        n=len(rows)
        acc=sum(x["answer"]==r["answer_letter"] for x,r in zip(outputs,rows,strict=True))/n
        jq=(b-a)/1000/n
        hits = [x["answer_cached_tokens"] for x in outputs]
        metrics=dict(prefix_caching=True, answer_temperature=0.0, answer_presence_penalty=0.0,
                     early_stops=sum(x["reasoning_end"]=="early_stop" for x in outputs),
                     answer_prompt_tokens=sum(x["answer_prefill"] for x in outputs),
                     answer_cached_tokens=None if None in hits else sum(hits),
                     revision=revision,batch=batch,job=job,model=model,n=n,accuracy=acc,jq=jq,apj=acc/jq,seconds=elapsed,
                     gpu=nv.nvmlDeviceGetUUID(gpu),start_mj=a,end_mj=b,
                     invalid=sum(x["answer"] is None for x in outputs),
                     answer_tokens=sum(x["answer_tokens"] for x in outputs),
                     at_budget=sum(x["capped"] for x in outputs),
                     truncated=0,  # A length stop on a validated one-token choice is complete.
                     mean_tokens=sum(x["tokens"] for x in outputs)/n)
        path.with_suffix(".jsonl").write_text("".join(json.dumps(x)+"\n" for x in outputs))
        path.with_suffix(".json").write_text(json.dumps(metrics,indent=2)+"\n")
        print("DONE",metrics,flush=True)

if __name__=="__main__":
    main(*sys.argv[1:])
