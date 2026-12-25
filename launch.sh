set -eu
cd /workspace
source env/bin/activate
export HF_HUB_OFFLINE=1
export VLLM_NO_USAGE_STATS=1
python -u bench.py "$@"
