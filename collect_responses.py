"""Run locally before pod shutdown. Pass the relative run directory under /workspace, if any."""
import collections
import gzip
import hashlib
import json
from pathlib import Path
import re
import subprocess
import sys
import tempfile


def verify(path, info):
    if hashlib.sha256(path.read_bytes()).hexdigest() != info["sha256"]:
        raise ValueError("Response checksum mismatch")
    counts = collections.Counter()
    with gzip.open(path, "rt", encoding="utf-8") as f:
        for line in f:
            row = json.loads(line)
            if not {"uuid", "stage", "text", "token_ids", "finish_reason", "stop_reason"} <= row.keys():
                raise ValueError("Incomplete response record")
            counts[row["uuid"], row["stage"]] += 1
    if sum(counts.values()) != info["records"]:
        raise ValueError("Response count mismatch")
    if info["complete"]:
        uids = {key[0] for key in counts}
        expected = collections.Counter((uid, stage) for uid in uids for stage in info["stages"])
        if len(uids) != info["questions"] or counts != expected:
            raise ValueError("Missing or duplicate response stage")


def remote(command, dest):
    subprocess.run(["bash", "-ec", 'source .work/remote; remote "$1"', "collect", command],
                   stdout=dest, check=True)


def collect(subdir="", root=Path(".work/responses")):
    if subdir and not re.fullmatch(r"[a-zA-Z0-9_-]+(?:/[a-zA-Z0-9_-]+)*", subdir):
        raise ValueError("Expected relative directory under /workspace")
    folder = (subdir + "/" if subdir else "") + ".work/responses"
    root.mkdir(mode=0o700, parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=root) as tmp:
        listing = Path(tmp) / "list"
        with listing.open("wb") as f:
            remote(f"cat {folder}/*.jsonl.meta", f)
        manifests = listing.read_text().splitlines()
        if not manifests:
            raise ValueError("No response archives found")
        for line in manifests:
            info = json.loads(line)
            name = info["file"]
            if not re.fullmatch(r"[0-9]+-[A-Za-z0-9_.-]+[.]jsonl[.]gz", name):
                raise ValueError("Invalid archive name")
            target = root / name
            if not target.exists():
                path = Path(tmp) / name
                with path.open("xb") as f:
                    remote(f"cat {folder}/{name}", f)
                path.chmod(0o600)
                verify(path, info)
                target.hardlink_to(path)
            else:
                verify(target, info)
            meta = target.with_suffix(".meta")
            meta.write_text(line+chr(10))
            meta.chmod(0o600)
            print("Verified", name, info["records"], "records",
                  "complete" if info["complete"] else "partial or failed run")


if __name__ == "__main__":
    collect(*sys.argv[1:])
