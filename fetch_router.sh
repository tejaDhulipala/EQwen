set -eu
cd /workspace
source env/bin/activate
export HF_HUB_DISABLE_XET=1
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("routellm/bert_gpt4_augmented", revision="86237e3df400762178ea98379477b8296e66d5e4",
                  local_dir="router", allow_patterns=["config.json","model.safetensors","tokenizer*",
                                                       "sentencepiece.bpe.model","special_tokens_map.json","LICENSE"])
PY
