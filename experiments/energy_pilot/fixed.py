"""Synthetic continuous generation. Run from the EQwen root."""
import csv
import json
from pathlib import Path
import subprocess
import sys
import time

HERE = Path(__file__).resolve().parent
SCHEDULE = [('bf16', 4201), ('q4', 4201), ('q4', 4202), ('bf16', 4202)]
PROMPT = "Write a long numbered catalog of imaginary planets. For each, invent a name and describe its landscape, climate and inhabitants in detail. Keep going for thousands of entries."

def trial(out, index):
    from infer import Pilot, PilotSteps, EOS
    arm,seed=SCHEDULE[index-1]
    print('Loading',index,arm,seed,flush=True)
    model=Pilot(arm)
    mx=model._mx
    text=model._tokenizer.apply_chat_template([{'role':'user','content':PROMPT}],
                tokenize=False,add_generation_prompt=True,enable_thinking=True)+'<think>\n'
    ids=model._encode(text)
    def generate(seed, blocks, count):
        with mx.stream(model._stream):
            mx.random.seed(seed)
            step=PilotSteps(model)
            step.prefill(ids[:-1])
            step.validate_cache_dtype()
            token=mx.array([ids[-1]])
            mx.eval(token)
            sampled=[]
            marks=[time.monotonic_ns()]
            for i in range(blocks):
                # Feed one token per step, with at most one queued lookahead.
                cur=step.draw(step.feed(token))
                step.queue(cur)
                for _ in range(count-1):
                    nxt=step.draw(step.feed(cur))
                    step.queue(nxt)
                    sampled.append(step.read(cur))
                    cur=nxt
                sampled.append(step.read(cur))
                token=cur
                step.sync(token)
                marks.append(time.monotonic_ns())
                print(arm,len(sampled),'tokens',round((marks[-1]-marks[-2])/1e9,3),'s',flush=True)
            assert all(x==len(ids)-1+len(sampled) for x in step.offsets())
            return sampled,marks,model.validate_kv(step.cache)
    generate(123,1,256)
    time.sleep(5)
    sampled,marks,kv=generate(seed,4,2048)
    assert len(sampled)==8192
    with (out/f'trial-{index}.json').open('x') as f:
        json.dump(dict(arm=arm,seed=seed,prompt_ids=ids,prompt=text,ids=sampled,
                 text=model._decode(sampled),boundaries_ns=marks,kv=kv,model=model.info,
                 eos_count=sum(x in EOS for x in sampled)),f)
    time.sleep(5)

def supervise(out):
    out.mkdir(parents=True,exist_ok=False)
    meter=subprocess.Popen([sys.executable,'-u',HERE/'meter.py',out,'models'])
    def health():
        if meter.poll() is not None:
            raise RuntimeError('Meter exited')
        now=time.monotonic_ns()
        for typ in ['smc','zeus']:
            with (out/f'models_{typ}.csv').open() as f:
                rows=list(csv.DictReader(f))
            if now-int(rows[-1]['end_ns'])>2.5e9:
                raise RuntimeError('Stale '+typ)
            if typ=='smc' and len(rows)>50 and len({r['PDTR'] for r in rows[-50:]})<2:
                raise RuntimeError('PDTR stalled')
        if len(rows)>10 and rows[-1]['dram_mj']==rows[-10]['dram_mj']:
            raise RuntimeError('DRAM stalled')
        return rows[-1]
    try:
        time.sleep(5)
        health()
        for i in range(1,5):
            start=health()
            proc=subprocess.Popen([sys.executable,'-u',__file__,out,str(i)])
            try:
                while proc.poll() is None:
                    time.sleep(1)
                    health()
                if proc.returncode:
                    raise RuntimeError(f'Trial {i} failed')
            finally:
                if proc.poll() is None:
                    proc.terminate()
                    proc.wait()
            end=health()
            for key in ('cpu_total_mj','gpu_mj','dram_mj'):
                assert int(end[key])>int(start[key])
    finally:
        (out/'stop').touch()
        if meter.wait(timeout=10):
            raise RuntimeError('Meter failure')

if __name__=='__main__':
    out=Path(sys.argv[1])
    if len(sys.argv)==2:
        supervise(out)
    else:
        trial(out,int(sys.argv[2]))
