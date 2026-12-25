# Purpose
**Summarize** literature reserach you do in this document. This file should be organized under headings by topic. For example, one heading could be about energy-aware routing strategies. Use bullet points and nested bullet points to write under each sub-heading. For citing, use markdown links where the link text is the in-text citation and the actual link is also included.

# Attention Mechanism (Example Heading)
- The attention mechanism can allow tokens to share context, and removing recurrent layers and only using attention can yeild 
SOTA results in lanaguage translation tasks. [Vaswani et al.](https://arxiv.org/pdf/1706.03762)

# Qwen3.5 decoding
- The [9B model card at the evaluated revision](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/README.md) recommends temperature 1, top-p 0.95, top-k 20, presence penalty 1.5 and repetition penalty 1 for general thinking and for non-thinking reasoning tasks.
  - Use the shared recommendation in a matched comparison to test whether it reduces repetition seen in experiment 2.

# Budgeted answers
- [Lorup, Concise-9B, sections 2 and 4](https://arxiv.org/pdf/2611.02278) used the same thinking sampler on Qwen3.5-9B. The base model averaged 15.6K tokens on 600 SuperGPQA questions with a 32K budget and a forced boxed answer for unfinished traces. This makes 8192 an aggressive cap. Their task formatting and scoring differ from ours. No board energy reported.
  - Test an explicit answer cue at the budget boundary. Avoid assuming early agreement guarantees a correct final answer. Their full-model training is outside scope.
- [vLLM ReasoningConfig](https://docs.vllm.ai/en/latest/api/vllm/config/) describes forcing the end string at the thinking limit. Local 0.19.1 builtin.py uses the configured token sequence for both detection and forcing. A custom multi-token sequence can miss a natural close. Use the natural delimiter as a stop token then prefill a separate answer cue, with both passes metered.

# Benchmark reproduction
- [Qwen3.5-9B model card](https://huggingface.co/Qwen/Qwen3.5-9B#best-practices) reports 58.2 on SuperGPQA. It recommends 32,768 output tokens generally and 81,920 for unusually complex benchmarks. Neither identifies the exact SuperGPQA run. The serving examples and Best Practices disagree on non-thinking reasoning sampling. Use the serving recommendation matching thinking, as frozen for experiment 4.
- [Alibaba release](https://www.alibabacloud.com/blog/602894) covers the larger flagship. No verified 9B SuperGPQA prompt, seed, cap or scorer found. Report our own matched comparisons independently.
- Baseline decision after human steering. Use the documented 32,768 general output limit on the frozen 256-question screen with the existing general thinking sampler and template. Count unfinished outputs as incorrect and disclose them. No forced cue or budget intervention on this plain run. Interpret as a capped baseline, independent of any revised target.
- [EleutherAI GPQA evaluation configuration](https://github.com/EleutherAI/lm-evaluation-harness/blob/main/lm_eval/tasks/gpqa/cot_zeroshot/_gpqa_cot_zeroshot_yaml) distinguishes strict and flexible choice extraction. This is related GPQA methodology, not an official SuperGPQA protocol. Preserve conservative extraction, accept explicit final option sentences and exact option echoes with letter/text agreement, reject conflicts. Retest before scaling.

# One-token final answers
- [vLLM reasoning limits](https://docs.vllm.ai/en/v0.22.0/features/reasoning_outputs/) and [sampling parameters](https://docs.vllm.ai/en/v0.19.0/api/vllm/) distinguish total generation limits and token allowlists. A one-token total cap applies only to direct inference or a separate answer pass. Use matching constraints for comparisons and meter all work. This is a possible inference method, not a verified requirement of the [SuperGPQA evaluation](https://github.com/SuperGPQA/SuperGPQA).
- [vLLM 0.19.1 SamplingParams](https://docs.vllm.ai/en/v0.19.1/api/vllm/sampling_params/) supports an allowed token list and stop IDs. Enforce the standing one-token rule by validating token IDs before sampling and checking returned IDs. For thinking, end the first pass on the closing delimiter or the cap, then request exactly one allowed letter. Meter the full re-prefill. A one-token length finish is expected in the constrained answer pass.
- [Lorup, Table 2 and forced-answer procedure](https://arxiv.org/pdf/2611.02278) reports 59.0% for unmodified Qwen3.5-9B on 600 SuperGPQA questions with 71 reaching the 32K thinking budget. The study solicited answers for those cases. Our experiment 6 counted all 25 cap hits wrong. This difference motivates separating reasoning and answer limits. It cannot quantify how many of our responses would have been correct.

# Preserving evaluation records
- [RunPod storage documentation](https://docs.runpod.io/get-started) confirms that stopping clears the container disk. For parser audits, save final answer text separately from private reasoning in ignored local storage before stopping. Aggregate metrics cannot recover the rejected answers.
- [vLLM 0.19.1 CompletionOutput](https://docs.vllm.ai/en/v0.19.1/api/vllm/outputs/) exposes text, token IDs, finish reason and stop reason. Save both stages before validating answers so malformed completions remain auditable. Serialize after the NVML endpoint and verify a local copy before pod shutdown. Keep raw records separate from public aggregate metrics.

# Diagnosing the SuperGPQA score gap
- The [official SuperGPQA evaluator](https://github.com/SuperGPQA/SuperGPQA/blob/main/eval/eval.py#L29-L127) searches the last line for a label, then the response, then tries matching option text. This differs from the strict parser in experiment 6. For diagnostics on preserved older completions, compare extractors on final answers only. Do not search reasoning for an answer or infer which scorer Alibaba used.
- [Lorup, sections 2 and 4](https://arxiv.org/pdf/2611.02278) uses a boxed cue and greedy forced output at the cap. Our seeded one-letter rule differs. First keep the reasoning prompt and 32768 budget fixed. If needed, compare a bare letter on a fresh line with the Answer cue on identical saved development prefixes, keeping the allowlist and sampler fixed. Test longer reasoning only on cap hits as a separate method with all extra GPU work included.

# Structured answer choices
- [vLLM 0.19.1 offline structured outputs](https://docs.vllm.ai/en/v0.19.1/features/structured_outputs/#offline-inference) uses StructuredOutputsParams(choice=...) inside SamplingParams. Apply this only to the answer pass, verify single-token letters before generation and check returned IDs. Stop the unrestricted reasoning pass at the closing delimiter or its budget, append the delimiter only when missing at the cap, and charge the full second prefill. This is a proposed alternative to the token ID allowlist.

# Forced letter boundaries and cache reuse
- The [pinned tokenizer](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/tokenizer.json) with tokenizers 0.23.3 encodes space plus A as token 357. Space and A separately are 220 and 32. All ten spaced letters are single tokens following the colon. Verify the joined encoding and retain a single-token mask alongside structured choices so a space alone cannot consume the answer budget.
- [vLLM penalties](https://docs.vllm.ai/en/v0.19.1/api/vllm/model_executor/layers/utils/) apply presence penalties to output tokens in the current request. The reasoning pass is prompt context for the fresh answer pass. Use zero penalty and greedy answer decoding for reproducible selection. Retain seeded sampling for reasoning.
- [Prefix caching](https://docs.vllm.ai/en/v0.19.1/features/automatic_prefix_caching/) skips eligible shared prefix work. Reset between jobs with [LLM.reset_prefix_cache](https://docs.vllm.ai/en/v0.19.1/api/vllm/entrypoints/llm/) and measure [num_cached_tokens](https://docs.vllm.ai/en/v0.19.1/api/vllm/outputs/) on answers. Cache eviction and hybrid model support may limit hits. Preserve raw early stops before repairing the prompt.
