# Steering residual datasets

Read before building, loading or comparing steering directions (Zhao et al. 2025, efficiency steering). It describes the two residual pools, their precision, layout and location. Last updated 2026-12-31.

## Pools

**Decision (user, 2026-12-31): the BF16 residuals from Experiment 10 are the steering data. Do not re-extract them with 8-bit weights.** The user expects the direction to carry over to the quantized model. Supporting evidence: a one-answer MLX check matched BF16 within 6% with 8-bit weights (steering_vectors/README.md). The within-question vector built from these residuals is steering_vectors/qwen3-0.6b_within_question_long_minus_short.npy. Validate it by steering the 8-bit model and checking length and accuracy.

Keep these two pools separate. They differ in weight precision, so a direction from one may not transfer exactly to the other. Measure the difference before steering the 8-bit model with a BF16 direction.

| Pool | Experiment | Generation | Residual extraction | Stored as | Questions |
|---|---|---|---|---|---|
| GPU BF16 | 10 | vLLM 0.36.0, BF16 weights, BF16 KV cache, RunPod RTX 3090 / 3090 Ti | transformers forward, BF16 weights, BF16 compute, on the laptop RTX A500 | float32 (exact upcast of BF16, no further rounding) | MATH train L2-4, n 0-999 |
| Mac 8-bit | 9 | mlx-lm, 8-bit weights (group 64), BF16 KV cache | hook inside the same 8-bit generation | float32 | MATH train L2-4, rotation order from n 0 |

Both pools use Qwen/Qwen3-0.6B (GPU revision c1899de289a04d12100db370d81485cdf75e47ca), the same prompt ids, thinking mode, temperature 0.6, top-p 0.95, top-k 20, 8 answers per question, a 32,768-token context, and an answer cap of 2,048 tokens after </think>. Tokens differ between pools: the samplers and numerics are different, so answers match in distribution only.

## Layout (both pools)

Each residual is a (29, 1024) array. Index 0 is the embedding output and index k is the output of block k (1-28), before the final norm.
- Final reasoning token: the token fed just before </think> was sampled (the last reasoning token), for answers that closed </think> naturally.
- Last prompt token: the '\n' after '<think>'.

## GPU BF16 pool (Experiment 10)

- Mac copy: ~/Coding/EQwen/results/runpod_gen/20261231T0900Z/exp10-pod{A,B,C,D}/. Laptop copy: results/runpod_gen/exp10-pod{A,B,C,D}/. Per-file SHA-256 checksums of the two copies match.
- Each graded/part-NNNNN/ folder holds:
  - resid_final.npy (k, 29, 1024) and resid_prompt.npy (k, 29, 1024): correct answers only.
  - index.json: [n, i] for each row of the two arrays.
  - grades.jsonl: every answer, with n, i, level, final_kind, finish, reasoning_tokens, answer_tokens and grade.
- raw/part-NNNNN.jsonl.gz holds the full text, token ids, seeds and gpu for every answer. Join it on (n, i).
- Totals: 1,000 questions, 8,000 answers, 6,652 correct residuals, 920 questions with at least 2 correct answers. Pooled: the 1,000 shortest correct answers have at most 853 reasoning tokens and the 1,000 longest at least 5,335. The pooled extremes are confounded with level (see FINDINGS), so the within-question contrast is the main analysis.

## Mac 8-bit pool (Experiment 9)

- results/steer_collect/20261230T2008Z/q/NNNNN/ on the Mac. Each holds resid_final.npy and resid_prompt.npy (8, 29, 1024), with one row per answer, all answers included. rows.json holds the grades and token ids.
