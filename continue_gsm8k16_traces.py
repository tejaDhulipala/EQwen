#!/usr/bin/env python3
"""Resume three GSM8K traces at their saved cutoff with a 32K context window."""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/Qwen_Qwen3-0.6B-Q4_K_M.gguf"
DATA = ROOT / "data/gsm8k_test_first16.json"
PREVIOUS = ROOT / "results/gsm8k16_uncapped.json"
OUT = ROOT / "results/gsm8k16_continuations_32k.json"
URL = "http://127.0.0.1:9931"
TARGETS = {6, 9, 12}


def request(path, payload=None, timeout=60):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        URL + path, data=body, headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


old = {r["index"]: r for r in json.loads(PREVIOUS.read_text())["results"]}
items = {i + 1: row for i, row in enumerate(json.loads(DATA.read_text()))}
server = subprocess.Popen([
    "llama-server", "-m", str(MODEL), "-ngl", "99", "-c", "32768",
    "--host", "127.0.0.1", "--port", "9931", "--reasoning", "on",
    "--reasoning-budget", "-1", "-n", "-1", "--jinja",
], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
out = {"model": str(MODEL.relative_to(ROOT)), "context_size": 32768,
       "method": "raw completion from the exact saved assistant reasoning prefix",
       "temperature": 0.6, "top_p": 0.95, "top_k": 20, "results": []}
try:
    t_ready = time.perf_counter()
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {server.returncode}")
        try:
            request("/health", timeout=2)
            break
        except Exception:
            if time.perf_counter() - t_ready > 600:
                raise TimeoutError("llama-server did not become ready")
            time.sleep(0.25)
    out["startup_seconds"] = time.perf_counter() - t_ready
    for idx in sorted(TARGETS):
        item, prior = items[idx], old[idx]
        user_text = (
            "Solve this grade-school math problem. Think carefully, then give the final answer. "
            "End with exactly one line in the form '#### number'.\n\n" + item["question"]
        )
        prompt = (
            "<|im_start|>user\n" + user_text + "<|im_end|>\n"
            "<|im_start|>assistant\n<think>\n" + prior["reasoning"]
        )
        t0 = time.perf_counter()
        result = request("/completion", {
            "prompt": prompt,
            "n_predict": -1,
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "special": True,
        }, timeout=7200)
        elapsed = time.perf_counter() - t0
        continuation = result.get("content", "")
        row = {
            "index": idx,
            "question": item["question"],
            "gold_answer": item["answer"],
            "original_trace_prefix": prior["reasoning"],
            "continuation": continuation,
            "stitched_trace": prior["reasoning"] + continuation,
            "finish_reason": result.get("stop_type"),
            "stop_word": result.get("stopping_word"),
            "prompt_tokens": result.get("tokens_evaluated"),
            "continuation_tokens": result.get("tokens_predicted"),
            "elapsed_seconds": elapsed,
        }
        out["results"].append(row)
        OUT.write_text(json.dumps(out, indent=2))
        print(f"Q{idx}: {elapsed:.1f}s, {row['continuation_tokens']} new tokens, "
              f"stop={row['finish_reason']}, chars={len(continuation)}", flush=True)
finally:
    server.terminate()
    try:
        server.wait(timeout=10)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
