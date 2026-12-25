set -eu
cd /workspace
export HF_HUB_DISABLE_XET=1
command -v uv || python -m pip install --target /workspace/tools uv
export PATH=/workspace/tools/bin:$PATH
uv venv --python 3.12 env
source env/bin/activate
uv pip install --no-cache huggingface_hub
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",local_dir="9B")' > model.log 2>&1 &
pid=$!
uv pip install --no-cache vllm==0.19.1
wait "$pid"
nvidia-smi
python -c 'import pynvml as p;p.nvmlInit();print(p.nvmlDeviceGetTotalEnergyConsumption(p.nvmlDeviceGetHandleByIndex(0)))'
touch ready
