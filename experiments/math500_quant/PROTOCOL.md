# Qwen3-0.6B 4-bit and 8-bit on the first 100 MATH-500 questions

Written 2026-12-29 before any scored quantized inference and before any BF16 score was viewed.

- Everything not listed here follows [the BF16 protocol](../math500_mlx/PROTOCOL.md): prompt, sampler, per-question seeds, 8,192 reasoning cap, 2,048 answer cap, answer prefill, batch size 1, BF16 KV cache, meter and grading. The code is a copy with only the weights, paths and question count changed.
- Questions are positions 1 to 100 of the same frozen order. The user chose this count, and chose to end BF16 at 300 of 500, before scores were viewed.
- Weights are mlx-community/Qwen3-0.6B-4bit and -8bit, affine with group size 64, pinned by revision and SHA-256 in decode.py. Both use the byte-identical tokenizer.json of the BF16 run. The BF16 tokenizer_config.json is used for all three, so the prompts match.
- No presence penalty, as in BF16. Qwen suggests 1.5 for quantized models, so these runs isolate precision and are not Qwen's recommended quantized setup.
- Order is 4-bit, then 8-bit, on the same evening after BF16. Precision is therefore confounded with time and background load. The load log and idle windows are kept for checking this.
- The comparison is paired on the 100 questions for BF16, 4-bit and 8-bit. Report accuracy, gross J per question, gross J per correct answer, correct answers per kJ, tokens, tokens/s, J per token and the share reaching the reasoning cap. Give 95% paired bootstrap intervals for differences and an exact McNemar test for accuracy.
- One sample per question. At 100 questions, only accuracy differences of roughly 10 points or more are likely to be resolved. A nonsignificant difference is not evidence of equal accuracy.
