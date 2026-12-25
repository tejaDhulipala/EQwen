from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

SEED = 20261225
FINAL_SIZE = 1000
SCREEN_SIZE = 256
VALIDATION_SIZE = 1024
FIELDS = ("uuid", "question", "options", "answer_letter")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def load_records(path: Path) -> list[dict]:
    records: list[dict] = []
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            stripped = line.strip()
            if not stripped:
                continue
            obj = json.loads(stripped)
            if not isinstance(obj, dict):
                raise ValueError(f"Line {line_no}: expected JSON object")
            for field in FIELDS:
                if field not in obj:
                    raise ValueError(f"Line {line_no}: missing field {field!r}")
            if not isinstance(obj["uuid"], str):
                raise ValueError(f"Line {line_no}: 'uuid' must be a string")
            if not isinstance(obj["question"], str):
                raise ValueError(f"Line {line_no}: 'question' must be a string")
            if not isinstance(obj["options"], list) or not all(
                isinstance(opt, str) for opt in obj["options"]
            ):
                raise ValueError(f"Line {line_no}: 'options' must be a list of strings")
            if not isinstance(obj["answer_letter"], str):
                raise ValueError(f"Line {line_no}: 'answer_letter' must be a string")
            records.append(
                {
                    "uuid": obj["uuid"],
                    "question": obj["question"],
                    "options": obj["options"],
                    "answer_letter": obj["answer_letter"],
                }
            )
    return records


def write_jsonl(path: Path, rows: list[dict]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Deterministically split SuperGPQA JSONL into final, screen, and validation sets."
    )
    parser.add_argument("input_jsonl", type=Path, help="Path to input SuperGPQA JSONL file")
    parser.add_argument("outdir", type=Path, help="Directory to write split JSONL files and manifest.json")
    args = parser.parse_args()

    input_path: Path = args.input_jsonl
    outdir: Path = args.outdir

    raw_sha256 = sha256_file(input_path)
    records = load_records(input_path)

    all_uuids = [r["uuid"] for r in records]
    assert len(all_uuids) == len(set(all_uuids)), "Duplicate uuid values found in input"

    total_needed = FINAL_SIZE + SCREEN_SIZE + VALIDATION_SIZE
    if len(records) < total_needed:
        raise ValueError(f"Expected at least {total_needed} records, found {len(records)}")

    rng = random.Random(SEED)
    rng.shuffle(records)

    splits = {
        "final": records[:FINAL_SIZE],
        "screen": records[FINAL_SIZE : FINAL_SIZE + SCREEN_SIZE],
        "validation": records[
            FINAL_SIZE + SCREEN_SIZE : FINAL_SIZE + SCREEN_SIZE + VALIDATION_SIZE
        ],
    }

    split_uuid_sets = {name: {r["uuid"] for r in rows} for name, rows in splits.items()}
    split_question_sets = {
        name: {r["question"].strip() for r in rows} for name, rows in splits.items()
    }

    names = list(splits.keys())
    for name, rows in splits.items():
        assert len(split_uuid_sets[name]) == len(rows), f"Duplicate uuid values in split {name}"
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            assert split_uuid_sets[a].isdisjoint(split_uuid_sets[b]), (
                f"UUID overlap detected between {a} and {b}"
            )
            assert split_question_sets[a].isdisjoint(split_question_sets[b]), (
                f"Question text overlap detected between {a} and {b}"
            )

    outdir.mkdir(parents=True, exist_ok=True)
    split_sha256: dict[str, str] = {}
    for name, rows in splits.items():
        out_path = outdir / f"{name}.jsonl"
        write_jsonl(out_path, rows)
        split_sha256[name] = sha256_file(out_path)

    manifest = {
        "seed": SEED,
        "input_file": str(input_path),
        "sha256_raw": raw_sha256,
        "total_input_records": len(records),
        "split_sizes": {name: len(rows) for name, rows in splits.items()},
        "split_sha256": split_sha256,
        "split_uuids": {name: [r["uuid"] for r in rows] for name, rows in splits.items()},
    }
    manifest_path = outdir / "manifest.json"
    with manifest_path.open("w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, ensure_ascii=False, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
