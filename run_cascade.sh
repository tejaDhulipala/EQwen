set -eu
cd /workspace
source env/bin/activate
export HF_HUB_OFFLINE=1 VLLM_NO_USAGE_STATS=1
case "$1" in
  smoke)
    python -u cascade.py bert:smoke
    python -u cascade.py direct:smoke
    ;;
  scores)
    python -u cascade.py bert:screen255 bert:item149
    python -u cascade.py direct:screen255 direct:item149
    ;;
  selected)
    python -u cascade.py margin:think random:think bert:think
    ;;
esac
