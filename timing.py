"""Fixed-work timing pilot. Decode prefixes are not answer attempts."""
from bench import prompt, letter_ids, response_archive
from score import parse
import time, json, hashlib
from pathlib import Path

def main():
    import pynvml as nv
    from vllm import LLM, SamplingParams
    nv.nvmlInit()
    gpu=nv.nvmlDeviceGetHandleByIndex(0)
    meter=lambda: nv.nvmlDeviceGetTotalEnergyConsumption(gpu)
    llm=LLM(model="./9B",dtype="bfloat16",max_model_len=16384,max_num_seqs=64,
            gpu_memory_utilization=.91, enable_prefix_caching=False,
            language_model_only=True, seed=20261225,generation_config="vllm")
    tok=llm.get_tokenizer()
    rows=list(map(json.loads,Path("screen.jsonl").read_text().splitlines()))
    def render(row,on):
        return tok.apply_chat_template([dict(role="user",content=prompt(row,"on" if on else "off"))],
                      enable_thinking=on, tokenize=False,add_generation_prompt=True)
    def measure(batch,on):
        data=rows[:64] if on else rows
        n=len(data)
        params=SamplingParams(temperature=1, top_k=20, top_p=.95, presence_penalty=1.5, seed=20261225,
                              max_tokens=96 if on else 1, allowed_token_ids=None if on else letter_ids(tok,10),
                              min_tokens=96 if on else 0,skip_special_tokens=False,
                              logprobs=None if on else 1)
        stage = "prefix96" if on else "answer"
        revision = hashlib.sha256(Path(__file__).read_bytes()+Path("bench.py").read_bytes()).hexdigest()
        with response_archive(f"timing-b{batch}-{stage}", data, [stage], revision) as capture:
            a=meter()
            t=time.monotonic()
            inputs=[render(r,on) for r in data]
            answers=[]
            for i in range(0,n,batch):
                output=llm.generate(inputs[i:i+batch],params,use_tqdm=False)
                capture(stage, data[i:i+batch], (o.outputs[0] for o in output))
                answers.extend(o.outputs[0] for o in output)
            correct=None if on else sum(parse(o.text.removesuffix("<|im_end|>").removesuffix("<|endoftext|>"),False)==r["answer_letter"] for o,r in zip(answers,data,strict=True))
            elapsed=time.monotonic()-t
            b=meter()
        assert len(answers)==n and b>a
        tokens=sum(len(o.token_ids) for o in answers)
        if on: assert tokens==96*n
        d=dict(batch=batch,work="prefix96" if on else "off",n=n,tokens=tokens,seconds=elapsed,
               jq=(b-a)/1000/n,accuracy=None if on else correct/n,start_mj=a,end_mj=b,
               gpu=nv.nvmlDeviceGetUUID(gpu))
        with open("timing.jsonl","a") as f: print(json.dumps(d),file=f)
        print("TIMING",d,flush=True)
    warm=dict(question="What is 2+3?",options=["5","6"])
    for on in [False,True]:
        llm.generate([render(warm,on)]*64,SamplingParams(temperature=0,max_tokens=32,logprobs=None if on else 1),use_tqdm=False)
    for batch in (64,32,16,8,4,1):
        measure(batch,False)
        measure(batch,True)
    print("FINISHED",flush=True)
if __name__=="__main__": main()
