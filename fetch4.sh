set -eu
cd /workspace
source env/bin/activate
export HF_HUB_DISABLE_XET=1
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Qwen/Qwen3.5-4B", revision="851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a",local_dir="4B")'
