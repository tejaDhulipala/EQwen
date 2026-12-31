#!/bin/bash
# Runs on the pod: install vLLM, download the model, start the job.
# Args: order bound price [only.json]
cd /workspace/exp10
ORDER=$1; BOUND=$2; PRICE=$3; ONLY=$4
[ -n "$BOUND" ] && echo $BOUND > out/bound
pip install -q --break-system-packages uv > install.log 2>&1
uv venv -q -p 3.12 /workspace/venv >> install.log 2>&1
VIRTUAL_ENV=/workspace/venv uv pip install -q "vllm==0.36.0" "huggingface_hub[hf_transfer]" >> install.log 2>&1
HF_HUB_ENABLE_HF_TRANSFER=1 /workspace/venv/bin/hf download Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca > dl.log 2>&1
echo "setup done $(date -u +%T)" >> install.log
exec /workspace/venv/bin/python gen.py --questions questions.jsonl --out out --target 1000 --order $ORDER --price $PRICE \
  --in-flight 12 --max-seqs 40 --flush-s 180 ${ONLY:+--only $ONLY} >> gen.log 2>&1
