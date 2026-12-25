set -eu
cd /workspace
source env/bin/activate
export HF_HUB_DISABLE_XET=1
python - <<'PY'
from huggingface_hub import snapshot_download
snapshot_download("Boesgaard/Concise-9B", revision="88182c975524d20422ed31422bb7a92ac5606543",
                  local_dir="concise-source", ignore_patterns=["assets/*", "README.md"])
PY
cd concise-source
# The README was updated after the manifest. Check all six model files.
test "$(grep -Ev '  (assets/|README.md)' MANIFEST.sha256 | wc -l)" -eq 6
grep -Ev '  (assets/|README.md)' MANIFEST.sha256 | sha256sum -c -
