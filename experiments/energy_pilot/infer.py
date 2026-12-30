"""Local MATH-500 inference payload for the externally monitored energy pilot."""

import argparse
from collections import Counter
import csv
from hashlib import file_digest, sha256
from importlib.metadata import version
from itertools import islice
import json
import os
from pathlib import Path
import sys
from time import sleep

os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

V1 = Path(__file__).resolve().parents[1] / "math500_mlx"
sys.path.insert(0, str(V1))
from decode import (ANSWER_CAP, ANSWER_PREFIX, CLOSE, EOS, OPEN, REASONING_CAP,
                    SAMPLE, Engine, _MLXSteps, _require)

WORK = Path(".work/math500")
BASE = WORK / "qwen"
WEIGHTS = {
    "bf16": "f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b",
    "q4": "392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2",
}
CONFIGS = {
    "bf16": "660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd",
    "q4": "15d3ac26c043ae477273ed5802ee0f0b33bb14f18c9d3dd70910c02d906e3f1f",
}
LAYERS, HEADS, HEAD_DIM, BITS, GROUP_SIZE = 28, 8, 128, 4, 64


def verified_hashes(pins):
    hashes = {}
    for path, expected in pins.items():
        with path.open("rb") as f:
            actual = file_digest(f, "sha256").hexdigest()
        _require(actual == expected, f"SHA-256 mismatch: {path}")
        hashes[str(path)] = actual
    return hashes


def questions():
    dataset, order = WORK / "test.jsonl", V1 / "order.csv"
    hashes = verified_hashes({
        dataset: "35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132",
        order: "02e86d55243c76cff1bcad849bbfd81bd69001fd1cea625933735136c5917b89",
    })
    rows = dataset.read_text(encoding="utf-8").splitlines()
    items = []
    with order.open(newline="", encoding="utf-8") as f:
        for position, row in enumerate(islice(csv.DictReader(f), 2), 1):
            item = json.loads(rows[int(row["source_row_zero_based"])])
            uid = item["unique_id"]
            order_key = sha256(f"eqwen-math500-v1|42|{uid}".encode()).hexdigest()
            _require((int(row["position"]), row["unique_id"], row["order_key"]) ==
                     (position, uid, order_key), "Frozen MATH-500 order mismatch")
            seed = int(sha256(f"eqwen-decode-v1|42|0|{uid}".encode()).hexdigest()[:8], 16)
            items.append((position, uid, item["problem"], seed))
    _require(len(items) == 2, "Expected two frozen questions")
    return items, hashes


class PilotSteps(_MLXSteps):
    def __init__(self, engine):
        super().__init__(engine)
        self.engine = engine

    def validate_cache_dtype(self):
        return self.engine.validate_kv(self.cache)


class Pilot(Engine):
    def __init__(self, arm):
        import mlx.core as mx

        _require(mx.metal.is_available(), "Metal is required")
        mx.set_default_device(mx.gpu)

        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from mlx_lm.generate import generation_stream
        from mlx_lm.models.cache import KVCache, QuantizedKVCache
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.utils import load_model, load_tokenizer

        packages = {name: version(name) for name in ("mlx", "mlx-lm", "transformers", "tokenizers")}
        _require(packages["mlx"] == "0.33.0" and packages["mlx-lm"] == "0.32.2",
                 "Expected the v1 MLX and MLX-LM versions")
        self._mx, self._stream, self._sampler = mx, generation_stream, make_sampler(**SAMPLE)
        self.q4 = arm == "q4"
        self.cache_type = QuantizedKVCache if self.q4 else KVCache
        self.float_dtype = mx.bfloat16

        path = WORK / "qwen_4bit" if self.q4 else BASE
        _require(list(path.glob("model*.safetensors")) == [path / "model.safetensors"],
                 "Expected exactly one local weight file")
        hashes = verified_hashes({
            path / "model.safetensors": WEIGHTS[arm],
            path / "config.json": CONFIGS[arm],
            BASE / "tokenizer.json": "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
            BASE / "tokenizer_config.json": "d5d09f07b48c3086c508b30d1c9114bd1189145b74e982a265350c923acd8101",
        })
        self._model, config = load_model(path, trust_remote_code=False)
        _require(config["model_type"] == "qwen3" and len(self._model.layers) == LAYERS,
                 "Expected the pinned Qwen3 model")
        params = [value for _, value in tree_flatten(self._model.parameters())]
        mx.eval(params)
        mx.synchronize()
        dtypes = Counter(str(value.dtype) for value in params)
        expected = {str(mx.bfloat16): 507, str(mx.uint32): 197} if self.q4 else {str(mx.bfloat16): 310}
        _require(dtypes == expected, f"Unexpected model parameter dtypes: {dtypes}")
        if self.q4:
            modules = [m for m in self._model.modules()
                       if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding))]
            _require(len(modules) == 197 and all(
                (m.bits, m.group_size, m.mode) == (BITS, GROUP_SIZE, "affine")
                and m.weight.dtype == mx.uint32 and m.scales.dtype == m.biases.dtype == mx.bfloat16
                for m in modules), "Unexpected Q4 weight storage or settings")

        self._tokenizer = load_tokenizer(
            BASE, {"local_files_only": True, "trust_remote_code": False}, eos_token_ids=sorted(EOS),
        )
        _require(set(self._tokenizer.eos_token_ids) == EOS, "Unexpected EOS IDs")
        for marker, token_id in (("<think>", OPEN), ("</think>", CLOSE),
                                 ("<|endoftext|>", 151643), ("<|im_end|>", 151645)):
            _require(self._encode(marker) == [token_id], f"Unexpected ID for {marker}")
        self._prefix_ids = self._encode(ANSWER_PREFIX)
        _require(self._decode(self._prefix_ids) == ANSWER_PREFIX, "Answer prefix did not round-trip")
        self.info = dict(model_path=str(path), tokenizer_path=str(BASE), input_sha256=hashes,
                         parameter_dtypes=dict(dtypes), parameter_bytes=sum(t.nbytes for t in params),
                         weight_quantization=dict(bits=BITS, group_size=GROUP_SIZE) if self.q4 else None,
                         packages=packages, batch_size=1,
                         sampling=SAMPLE, clock="time.monotonic_ns",
                         decoder_sha256=sha256((V1 / "decode.py").read_bytes()).hexdigest())

    def _new_cache(self, model):
        args = dict(bits=BITS, group_size=GROUP_SIZE) if self.q4 else {}
        return [self.cache_type(**args) for _ in model.layers]

    def validate_kv(self, cache):
        _require(len(cache) == LAYERS, "Missing KV layers")
        layers = []
        mx = self._mx
        dtypes = (mx.uint32, self.float_dtype, self.float_dtype) if self.q4 else (self.float_dtype,)
        groups = HEAD_DIM // GROUP_SIZE
        widths = (HEAD_DIM * BITS // 32, groups, groups) if self.q4 else (HEAD_DIM,)
        for index, layer in enumerate(cache):
            _require(type(layer) is self.cache_type and layer.offset > 0,
                     f"Unexpected KV type or empty cache at layer {index}")
            if self.q4:
                _require((layer.bits, layer.group_size) == (BITS, GROUP_SIZE),
                         f"Unexpected Q4 KV settings at layer {index}")
            storage = {}
            for name in ("keys", "values"):
                data = getattr(layer, name)
                arrays = data if self.q4 else (data,)
                _require(isinstance(arrays, tuple) and len(arrays) == len(widths),
                         f"Unexpected {name} layout at layer {index}")
                for arr, dtype, width in zip(arrays, dtypes, widths):
                    _require(isinstance(arr, mx.array) and arr.dtype == dtype and arr.ndim == 4
                             and arr.shape[:2] == (1, HEADS)
                             and arr.shape[2] >= layer.offset and arr.shape[3] == width,
                             f"Unexpected {name} storage at layer {index}")
                storage[name] = [dict(dtype=str(a.dtype), shape=list(a.shape)) for a in arrays]
            layers.append(dict(layer=index, offset=layer.offset, **storage))
        return dict(type=self.cache_type.__name__, bits=BITS if self.q4 else None,
                    group_size=GROUP_SIZE if self.q4 else None, layers=layers)

    def infer(self, problem, seed, emit, reasoning_cap=REASONING_CAP, answer_cap=ANSWER_CAP):
        mx = self._mx
        mx.synchronize()
        mx.synchronize(self._stream)
        mx.reset_peak_memory()
        with mx.stream(self._stream):
            mx.random.seed(seed)
            steps = PilotSteps(self)
            result = self._request(problem, seed, emit, lambda: False, True,
                                   reasoning_cap, answer_cap, lambda: steps)
        result["kv"] = self.validate_kv(steps.cache)
        return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("arm", choices=WEIGHTS)
    parser.add_argument("outdir", type=Path)
    args = parser.parse_args()
    items, hashes = questions()
    args.outdir.mkdir(parents=True, exist_ok=True)
    paths = [args.outdir / f"{args.arm}-{position}.json" for position, *_ in items]
    for path in paths:
        if path.exists():
            raise FileExistsError(path)
    print(f"{args.arm}: validating and loading local model", flush=True)
    pilot = Pilot(args.arm)
    pilot.info["input_sha256"].update(hashes)

    print(f"{args.arm}: synthetic warm-up", flush=True)
    pilot.infer("What is 1 + 1?", 0xE200, lambda *a, **kw: None, 32, 16)
    print(f"{args.arm}: settling for 5 s", flush=True)
    sleep(5)
    for (position, uid, problem, seed), path in zip(items, paths):
        print(f"{args.arm} {position}/2: {uid}", flush=True)

        def progress(kind, phase, phase_tokens, **fields):
            if kind == "checkpoint" and phase_tokens % 512 == 0:
                print(f"{args.arm} {position}/2: {phase} {phase_tokens} tokens", flush=True)

        result = pilot.infer(problem, seed, progress)
        ids = result["sampled_ids"].copy()
        for injection in result["injections"]:
            offset = injection["token_offset"] - len(result["prompt_ids"])
            ids[offset:offset] = injection["ids"]
        result.update(arm=args.arm, position=position, id=uid, unique_id=uid, question=problem,
                      prompt=result["rendered_text"], generated_ids=ids,
                      generated_text=pilot._decode(ids), sampled_tokens=result["sampled_count"],
                      reasoning_tokens=len(result["reasoning_ids"]), answer_tokens=len(result["answer_ids"]),
                      decode_start_ns=result["phases"]["reasoning"][0], model=pilot.info)
        with path.open("x", encoding="utf-8") as f:
            json.dump(result, f, ensure_ascii=False, allow_nan=False)
            f.write("\n")
        print(f"{args.arm} {position}/2: saved {path}", flush=True)
        sleep(5 if position == 1 else 4)
    print(f"{args.arm}: complete", flush=True)


if __name__ == "__main__":
    main()
