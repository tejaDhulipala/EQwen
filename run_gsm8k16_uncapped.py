#!/usr/bin/env python3
"""Time Qwen3-0.6B thinking-mode inference on the first 16 GSM8K test items."""

import json
import subprocess
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "models/Qwen_Qwen3-0.6B-Q4_K_M.gguf"
DATA = ROOT / "data/gsm8k_test_first16.json"
OUT = ROOT / "results/gsm8k16_uncapped.json"
URL = "http://127.0.0.1:9931"


def request(path, payload=None, timeout=60):
    body = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(
        URL + path,
        data=body,
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.load(resp)


items = json.loads(DATA.read_text())
cmd = [
    "llama-server", "-m", str(MODEL), "-ngl", "99", "-c", "8192",
    "--host", "127.0.0.1", "--port", "9931", "--reasoning", "on",
    "--reasoning-budget", "-1", "-n", "-1", "--jinja",
]
started = time.perf_counter()
server = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
try:
    ready_start = time.perf_counter()
    while True:
        if server.poll() is not None:
            raise RuntimeError(f"llama-server exited with status {server.returncode}")
        try:
            request("/health", timeout=2)
            break
        except Exception:
            if time.perf_counter() - ready_start > 600:
                raise TimeoutError("llama-server did not become ready in 10 minutes")
            time.sleep(0.25)
    ready_seconds = time.perf_counter() - ready_start
    inference_start = time.perf_counter()
    results = []
    for idx, item in enumerate(items, 1):
        prompt = (
            "Solve this grade-school math problem. Think carefully, then give the final answer. "
            "End with exactly one line in the form '#### number'.\n\n"
            + item["question"]
        )
        t0 = time.perf_counter()
        response = request("/v1/chat/completions", {
            "model": "local-model",
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.6,
            "top_p": 0.95,
            "top_k": 20,
            "stream": False,
        }, timeout=7200)
        elapsed = time.perf_counter() - t0
        choice = response["choices"][0]
        message = choice["message"]
        result = {
            "index": idx,
            "question": item["question"],
            "gold_answer": item["answer"],
            "reasoning": message.get("reasoning_content", ""),
            "response": message.get("content", ""),
            "finish_reason": choice.get("finish_reason"),
            "elapsed_seconds": elapsed,
            "usage": response.get("usage", {}),
        }
        results.append(result)
        OUT.write_text(json.dumps({
            "model": str(MODEL.relative_to(ROOT)),
            "quantization": "Q4_K_M",
            "reasoning": "on",
            "reasoning_budget": -1,
            "generation_limit": -1,
            "startup_seconds": ready_seconds,
            "results": results,
        }, indent=2))
        print(f"{idx:02d}/16  {elapsed:.2f}s  completion_tokens={result['usage'].get('completion_tokens', '?')}", flush=True)
    inference_seconds = time.perf_counter() - inference_start
    total_seconds = time.perf_counter() - started
    summary = {
        "model": str(MODEL.relative_to(ROOT)),
        "quantization": "Q4_K_M",
        "reasoning": "on",
        "reasoning_budget": -1,
        "generation_limit": -1,
        "startup_seconds": ready_seconds,
        "inference_seconds": inference_seconds,
        "total_seconds_including_startup": total_seconds,
        "mean_seconds_per_question": inference_seconds / len(items),
        "results": results,
    }
    OUT.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "results"}, indent=2))
finally:
    server.terminate()
    try:
        server.wait(timeout=10)
    except subprocess.TimeoutExpired:
        server.kill()
        server.wait()
