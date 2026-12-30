# RunPod generation job (handoff, 2026-12-30)

Read after CURRENT-STATE.md if you are the agent running RunPod work. The previous researcher session ran on the Mac mini, which the user reaches by SSH. Your session runs on the user's laptop, where the RunPod CLI is set up. You cannot reach the Mac yourself; the user moves files between the two machines with scp.

## Why this job exists

Experiment 9, running on the Mac, collects data for an efficiency-steering direction (Zhao et al. 2025, arXiv 2506.15647, Section 4.2). Its residual stream is captured at the final reasoning token of correct answers, with short and long answers to the same question contrasted. The Mac produces about 150-370 tokens/s, roughly 30 questions an hour, because decoding is bound by KV-cache bandwidth (about 120 GB/s) and mlx-lm's batch cache pads every row to the longest one. One question averages 22,400 generated tokens (8 answers, 8,700-57,800 in total). A single GPU with vLLM (paged attention, no padding, 1-2 TB/s) should do roughly 10-50x better. The user has **$1.50** of RunPod credit for this. Budget is a hard limit: stop the pod before the credit runs out, and always terminate the pod at the end.

## What to build and run

Generate answers on the GPU; extract residuals later on the Mac. Keep the pod's time for generation only.

1. **Input.** [experiments/runpod_gen/questions.jsonl](../../experiments/runpod_gen/questions.jsonl), 4,044 rows (sha256 f011cd060d1f3a3e690e527ceacecf88632bb695151cf88bb06289670418979f). The rows are MATH train Levels 2, 3, 4 in the Experiment 9 rotation order (L2, L3, L4, ...), with fields n, id, level, subject, answer, solution, prompt_ids and prompt_text. `prompt_ids` are the exact Qwen3 chat-template tokens with thinking on, ending with `<think>\n`; they match the Mac run's prompts on every question checked. **Feed `prompt_ids` directly** (vLLM TokensPrompt); do not re-render the chat template.
2. **Model.** `Qwen/Qwen3-0.6B` from Hugging Face, BF16. This is not the Mac's MLX 8-bit model, which vLLM cannot load. Record the model revision (commit hash) and the vLLM version.
3. **Sampling.** n=8 samples per question, temperature 0.6, top_p 0.95, top_k 20, min_p 0, no repetition penalty. `max_tokens = 32768 - len(prompt_ids)`. Do not stop on `</think>` (token 151668). Stop on EOS (151643, 151645), which are vLLM's defaults for this model. The Mac caps answers at 2,048 tokens after `</think>`; vLLM cannot cap per phase, so let it run and apply the 2,048 answer cap when grading. Record a seed (e.g. `seed=42` in SamplingParams per request, or a global seed); exact token replay across hardware is not expected.
4. **Throughput.** Submit many questions at once, e.g. chunks of 64-256 questions per `llm.generate` call, so vLLM's scheduler keeps the GPU full. Use `max_model_len=32768`. Set `gpu_memory_utilization` around 0.9. Let vLLM pick the batch size. Prefix caching helps, since the 8 samples share a prompt.
5. **Output.** One JSON line per question, in gzip files of about 50-100 questions each (`out/part-00000.jsonl.gz`, ...). Each line: n, id, level, then `samples`, a list of 8 entries, each with token_ids, finish_reason and text. Write each file atomically (tmp then rename) as soon as its chunk finishes, so nothing is lost if the pod dies. Resume by skipping questions already written. Also write `manifest.json`: GPU type, $/hour, vLLM and torch versions, model revision, sampling params, start/end times, questions done, tokens generated, tokens/s.
6. **Order.** Start at n=0 and go in order. The Mac has already done about the first 10-20 questions in 8-bit. The overlap is useful for comparing BF16 and 8-bit on the same questions, not a waste.

## How to spend the $1.50

- Pick the cheapest GPU with high memory bandwidth and at least 24 GB: RTX 4090, RTX A5000/A6000, L4 or A40 are reasonable. Check live prices with the CLI first. KV for one 32k-token answer is about 3.75 GB (Qwen3-0.6B: 28 layers x 8 KV heads x 128 dims x 2 x 2 bytes = 114,688 bytes per token), so more GPU memory means more concurrent long answers.
- **Before renting**, write and syntax-check the script on the laptop, and test the input, output and resume logic with a fake generator. Paid minutes must not go to debugging.
- On the pod: install vLLM (a template with vLLM preinstalled saves time), download the model, then run a **2-question test**. Check: 8 samples each, text decodes, `</think>` appears inside the text and generation does not stop there, finish reasons are sensible, and output files are written. Measure tokens/s on the test.
- Then run the full job with a hard stop on time, keeping enough margin to download outputs and terminate the pod before the credit is gone. Rough expectation: 3,000-8,000 tokens/s, so about 500-1,300 questions an hour. This is an estimate, not a measurement.
- Download `out/` and `manifest.json` to the laptop, **terminate the pod**, and tell the user the file size and path. The user will scp it to the Mac at `results/runpod_gen/<UTC timestamp>/`.

## After the data reaches the Mac (Mac session's job, for reference)

The Mac session will extract residuals with a teacher-forced forward pass over each answer using the 8-bit MLX model (and BF16 for a subset, to measure how much quantization changes the direction). It saves the 29-point residual stream (embedding plus 28 blocks, before the final norm) at the final reasoning token (the token just before `</think>`) and at the last prompt token. It then grades with the project grader (answers capped at 2,048 tokens after `</think>`, boxed answer vs reference, symbolic match). The hook and forward are in [experiments/steer_collect/steer.py](../../experiments/steer_collect/steer.py) (`Wrap`). Keep the GPU BF16 pool labelled separately from the Mac 8-bit pool (Experiment 9).

## Rules that apply

- Log the job as Experiment 10 in context/EXPERIMENT-LOG.md, following its format: plan, GPU, cost, throughput and anything that went wrong.
- Make no energy claims from the GPU run. It produces data only.
- Do not commit the outputs to git; they will be hundreds of MB. `results/` is gitignored.
- Report problems immediately and plainly. The user dislikes surprises.
