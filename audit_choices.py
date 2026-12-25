"""Independently verify a private, collected development run against its summary."""
import gzip
import hashlib
import json
import math
import sys
from collections import Counter
from pathlib import Path

from collect_responses import verify


def audit(path, root=Path(".work")):
    path = Path(path)
    summary = json.loads(path.read_text())
    split, mode, limit = summary["job"].split("-")
    assert split in ("smoke", "screen255", "item149", "screen", "local8")
    rows = list(map(json.loads, (root / "data/screen.jsonl").read_text().splitlines()))
    assert len(rows) == 256 and len({r["uuid"] for r in rows}) == 256
    if split == "local8":
        screen = {r["uuid"] for r in rows}
        rows = list(map(json.loads, (root / "data/validation.jsonl").read_text().splitlines()[:8]))
        assert summary["batch"] == 1 and len({r["uuid"] for r in rows} - screen) == 8
    elif split == "smoke":
        rows = rows[:summary["batch"]]
    elif split == "screen255":
        del rows[148]
    elif split == "item149":
        rows = rows[148:149]

    answers = list(map(json.loads, path.with_suffix(".jsonl").read_text().splitlines()))
    assert len(rows) == summary["n"] == len(answers) == summary["answer_tokens"]
    assert summary["invalid"] == summary["truncated"] == 0
    current = hashlib.sha256(Path("bench.py").read_bytes() + Path("score.py").read_bytes()).hexdigest()
    if summary["revision"] != current:
        # Verify historical runs against the boxed baseline revision before local8.
        from subprocess import check_output
        assert split != "local8"
        code = b"".join(check_output(["git", "show", f"0a41133:{f}"]) for f in ("bench.py","score.py"))
        assert summary["revision"] == hashlib.sha256(code).hexdigest()
    matches = []
    for meta in (root / "responses").glob(f"*-{path.stem}.jsonl.meta"):
        info = json.loads(meta.read_text())
        if info["complete"] and info["revision"] == summary["revision"]:
            matches.append(info)
    info, = matches
    archive = root / "responses" / info["file"]
    verify(archive, info)
    assert info["questions"] == len(rows)
    assert info["stages"] == (["reasoning", "answer"] if mode == "on" else ["answer"])
    with gzip.open(archive, "rt") as f:
        raw = {(x["uuid"], x["stage"]): x for x in map(json.loads, f)}

    correct, tokens, endings = [], [], Counter()
    for row, answer in zip(rows, answers, strict=True):
        uid = row["uuid"]
        assert uid == answer["uuid"]
        letter = answer["answer"]
        assert len(letter) == 1 and letter in "ABCDEFGHIJ"[:len(row["options"])]
        final = raw[uid, "answer"]
        assert final["text"] == letter and final["token_ids"] == [ord(letter)-33]
        assert final["finish_reason"] in ("length", "stop")
        assert answer["answer_tokens"] == 1
        correct.append(letter == row["answer_letter"])
        n = 1
        end = "off"
        if mode == "on":
            trace = raw[uid, "reasoning"]
            ids = trace["token_ids"]
            n += len(ids)
            assert len(ids) <= int(limit) and 248069 not in ids[:-1]
            if ids[-1:] == [248069]:
                end = "natural"
            elif trace["finish_reason"] == "length":
                assert len(ids) == int(limit)
                end = "capped"
            else:
                assert trace["finish_reason"] == "stop"
                end = "early_stop"
        assert end == answer["reasoning_end"] and (end == "capped") == answer["capped"]
        assert n == answer["tokens"]
        tokens.append(n)
        endings[end] += 1
    assert endings["capped"] == summary["at_budget"]
    assert endings["early_stop"] == summary["early_stops"]
    assert math.isclose(sum(tokens)/len(rows), summary["mean_tokens"])
    assert sum(correct)/len(rows) == summary["accuracy"]
    joules = (summary["end_mj"] - summary["start_mj"]) / 1000
    assert joules > 0 and summary["seconds"] > 0
    assert math.isclose(joules/len(rows), summary["jq"])
    assert math.isclose(sum(correct)/joules, summary["apj"])
    print(path.stem, summary["gpu"][:12], sum(correct), len(rows), dict(endings),
          "W", round(joules/summary["seconds"], 2), "cached",
          summary["answer_cached_tokens"], "/", summary["answer_prompt_tokens"],
          "sha256", info["sha256"])
    return summary, correct


if __name__ == "__main__":
    for filename in sys.argv[1:]:
        audit(filename)
