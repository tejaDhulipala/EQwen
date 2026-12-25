"""Package the pinned text-only Concise weights for vLLM 0.19.1 language_model_only."""
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile

PARENT = Path("9B")
SOURCE = Path("concise-source")
OUTPUT = Path("Concise")
PREFIX = "model.language_model."


def read_header(stream):
    size, = struct.unpack("<Q", stream.read(8))
    if not 0 < size <= 100_000_000:
        raise ValueError("Bad safetensors header size")
    return json.loads(stream.read(size))


def translate(header):
    result = {}
    for name, descriptor in header.items():
        if name.startswith("model.") and not name.startswith(PREFIX):
            name = PREFIX + name.removeprefix("model.")
        if name in result:
            raise ValueError(f"Duplicate tensor {name}")
        result[name] = descriptor
    return result


def repackage(src, dst, expected):
    with src.open("rb") as inp:
        header = translate(read_header(inp))
        actual = {k: (v["shape"], v["dtype"]) for k, v in header.items() if k != "__metadata__"}
        if expected != actual:
            raise ValueError("Mismatch with parent text tensor names, shapes or dtypes")
        data = json.dumps(header, separators=(",", ":")).encode()
        data += b" " * (-len(data) % 8)
        digest = hashlib.sha256()
        with dst.open("xb") as out:
            out.write(struct.pack("<Q", len(data)))
            out.write(data)
            while block := inp.read(8 << 20):
                digest.update(block)
                out.write(block)
    with dst.open("rb") as check:
        if read_header(check) != header or hashlib.file_digest(check, "sha256").digest() != digest.digest():
            raise ValueError("Converted payload mismatch")
    print(len(actual), "text tensors, payload SHA256", digest.hexdigest())


def verify_metadata():
    from transformers import AutoTokenizer
    base, source = [json.loads((p / "config.json").read_text()) for p in (PARENT, SOURCE)]
    text = base["text_config"]
    if source.pop("architectures") != ["Qwen3_5ForCausalLM"]:
        raise ValueError("Unexpected architecture")
    if source.pop("partial_rotary_factor") != text["rope_parameters"]["partial_rotary_factor"]:
        raise ValueError("RoPE mismatch")
    if source.pop("tie_word_embeddings") != base["tie_word_embeddings"]:
        raise ValueError("Output projection mismatch")
    # The donor disables caching for training. Use the parent inference configuration.
    source.pop("transformers_version")
    source["use_cache"] = text["use_cache"]
    for key in ("bos_token_id", "pad_token_id"):
        if key not in text and source.get(key) is None:
            source.pop(key, None)
    if text != source:
        raise ValueError("Text config mismatch")
    if (PARENT/"chat_template.jinja").read_bytes() != (SOURCE/"chat_template.jinja").read_bytes():
        raise ValueError("Chat template mismatch")
    a, b = [AutoTokenizer.from_pretrained(str(p.resolve()), local_files_only=True) for p in (PARENT, SOURCE)]
    if a.get_vocab() != b.get_vocab() or a.eos_token_id != b.eos_token_id:
        raise ValueError("Tokenizer mismatch")
    for mode in (True,False):
        messages = [dict(role="user", content=r"Test λ. Give one final answer in \boxed{...}.")]
        ids = [t.apply_chat_template(messages, tokenize=True, enable_thinking=mode,
                                     add_generation_prompt=True, return_dict=False) for t in (a,b)]
        if ids[0] != ids[1]:
            raise ValueError("Rendered IDs differ")
    print("Matched text config, template and", len(a.get_vocab()), "token IDs")


def main():
    if OUTPUT.exists():
        raise FileExistsError(OUTPUT)
    verify_metadata()
    expected = {}
    for shard in PARENT.glob("*.safetensors"):
        with shard.open("rb") as inp:
            for name, desc in read_header(inp).items():
                if name.startswith(PREFIX) or name == "lm_head.weight":
                    expected[name] = desc["shape"], desc["dtype"]
    if "lm_head.weight" not in expected:
        raise ValueError("Missing parent text weights")
    # The published donor stores even the parent's F32 GDN vectors in BF16.
    vectors = {f"{PREFIX}layers.{i}.linear_attn.{suffix}"
               for i, kind in enumerate(json.loads((PARENT/"config.json").read_text())["text_config"]["layer_types"])
               if kind == "linear_attention" for suffix in ("A_log", "norm.weight")}
    if len(vectors) != 48 or vectors != {k for k, (_, dtype) in expected.items() if dtype == "F32"}:
        raise ValueError("Unexpected parent GDN precision")
    for key in vectors:
        expected[key] = expected[key][0], "BF16"
    with tempfile.TemporaryDirectory(dir=".") as tmp:
        folder = Path(tmp)
        for path in PARENT.iterdir():
            if path.is_file() and path.suffix in {".json",".jinja",".txt"} and ".index." not in path.name:
                shutil.copyfile(path,folder/path.name)
        repackage(SOURCE/"model.safetensors", folder/"model.safetensors", expected)
        folder.rename(OUTPUT)


if __name__ == "__main__":
    main()
