# Purpose
The purpose of this file is to describe findings noticed, general trends throughout experiments, and conjectures with mounting evidence. You may delete findings if the counterevidence outweighs the evidence after further experimentation. 

# Format
Use the following format for each finding.
## Title (No more than 15-word description of finding)
### Evidence
Evidence that supports this finding. Can reference experiment numbers in EXPERIMENT-LOG.md.
### Counterevidence
Evidence that does not support this finding. Can be empty. Can reference experiment numbers in EXPERIMENT-LOG.md.

# Example Finding   
## Not Using CV Leads to Large Discrepency Between Val and Test
### Evidence
The model configs from experiments 3, 6, 9 were tested on the Kaggle private dataset and received F2 scores 0.1 less than their validation score. However, online blog posts showed a much smaller gap when using CV. 
### Counterevidence
None.

# Findings

## Correct GSM8K Traces Often Continue After a Correct Derivation
### Evidence
In Experiment 1, several correct Qwen3-0.6B traces reached the gold result and then repeated or rechecked it before ending the reasoning trace (notably items 1, 2, 7, 10, 11, 14, 15, and 16). For example, item 11 derives 366, then reiterates the calculation and answer. All completed traces were also broadly verbose. Full traces are in `results/gsm8k16_uncapped.json`.
### Counterevidence
This is a qualitative reading of 16 items. A trace shows that a correct result appeared before generation ended; it does not reveal when the model internally considered its answer settled. Verbosity throughout the trace also means post-answer continuation is only one part of the token overhead.

## Unrestricted Qwen3 Can Continue Reasoning for Thousands of Tokens Without Correcting Errors
### Evidence
In Experiment 2, after resuming the three traces at the 8,192-token cutoff, two stopped naturally after 5,069 and 9,438 more tokens but gave wrong answers. The third kept repeating “Wait, no!” until the 32,768-token context limit, despite having derived the gold answer earlier in its trace.
### Counterevidence
Only three selected GSM8K items were examined, and these were fresh sampled continuations with rebuilt KV caches, not exact continuations of the original sampled trajectories. This is preliminary evidence, not an estimated frequency of looping.

## Questions Reaching the Reasoning Cap Use Most Energy and Are Usually Wrong
### Evidence
In Experiment 3 (BF16, 300 MATH-500 questions), 62 questions reached the 8,192-token cap. They used 53% of compute energy and 14 were correct (22.6%), against 193 of 238 (81.1%) for the rest. In Experiment 4 (4-bit, 45 questions), 16 capped questions used 67% of compute energy and 5 were correct, against 25 of 29 for the rest.
### Counterevidence
Capped questions are harder, so this does not show that a lower cap would keep accuracy. Energy excludes DRAM.

## DRAM Is a Large Part of Decode Energy on the M4
### Evidence
In Experiment 4, IOReport showed about 2.75 W of DRAM power during 4-bit decode and 0.04 W at idle, beside about 9 W of compute. A 45 s BF16 reading gave about 3.0 W, near 32% of compute plus DRAM. powermetrics omits this.
### Counterevidence
The readings are short and the counter has not been checked against a wall meter or another sensor.

## MATH-500 Measures Mostly Decode Time on This Baseline
### Evidence
The archived [Experiment 3 measurements](../results/math500_mlx/20261229T232258.864596Z/report-001/measurements.csv) give 61.82 s of prompt prefill over 20,243.75 s of requests (0.31%). Median prompt length was 74 tokens and maximum 816. Median prefill took 108 ms. In 205 of 300 cases fewer than five meter intervals overlapped prefill.
### Counterevidence
Elapsed time alone does not establish an energy share. Longer prompts, shorter outputs, other models and changed execution settings can shift the balance.

## 4-Bit Weights and KV Halve Energy at Equal Length but Break the Output
### Evidence
In Experiment 6, with exactly 2,048 tokens per request, 4-bit weights + 4-bit KV used 48.6% less PDTR energy and 44.2% less Zeus component energy than BF16, on two questions with close agreement. All four 4-bit weight + KV requests in Experiments 5 and 6 became repetitive. Experiment 4, with 4-bit weights only, stayed near BF16 accuracy.
### Counterevidence
The same two questions were used in both experiments. KV quantization has not been isolated as the cause. In Experiment 5, with far longer 4-bit outputs, the gross saving per token was only about 6%.

## Fast 4-Bit Decoding Runs Its CPU Work on Performance Cores
### Evidence
In the Experiment 6 follow-up, 4-bit weights + KV drew 2.6 W of CPU, 98% on the performance cluster. BF16 drew 0.17 W, mostly on the efficiency cluster, despite more CPU time per token. Background priority cut 4-bit CPU power to 0.16 W and Zeus energy per token by about 56%, at 3.4 times lower speed.
### Counterevidence
Short single runs on one prompt. Background priority also lowered GPU power, so it does not isolate core placement. Whole-machine energy was not measured.

## 4-Bit Weights Halve Energy per Token at Equal Length on the M4
### Evidence
Experiment 7: at exactly 2,048 tokens, 4-bit weights with BF16 KV used 50.8% less PDTR and 48.9% less Zeus energy than BF16, with coherent output, 50.6% and 51.0% per question, robust to timing shifts. Adding 4-bit KV (Experiment 6) gave 48.6% and broke the output.
### Counterevidence
Two questions. Experiment 4, at natural lengths, showed equal energy per question because 4-bit wrote about 33% more tokens. The per-token saving does not carry over to per-answer energy unless length is controlled.


## 8-Bit Weights Give the Best Energy per Correct Answer on Qwen3-0.6B
### Evidence
Experiment 8, 100 MATH-500 questions, interleaved and paired: 8-bit weights saved 22.9% PDTR [10.0, 34.6] and 25.4% Zeus per question against BF16. Accuracy was 76% against 73%, tokens per question were the same, and it ran 34% faster. Energy per correct answer was 1,214 J, against 1,639 J for BF16 and 1,643 J for 4-bit.
### Counterevidence
One run of 100 questions on one machine with one sample each. The accuracy intervals are wide (+3 points [-5, +11]).

## Aggressive Quantization Lengthens Reasoning and Cancels Its per-Token Energy Saving
### Evidence
In Experiment 8, 4-bit weights cut energy per token by 36.5% but wrote 34% more tokens (36 against 22 questions hit the 8k cap) and lost 11 points of accuracy. Energy per correct answer was equal to BF16. This repeats Experiment 4 on a matched, interleaved set with DRAM measured.
### Counterevidence
Experiment 7 shows the per-token saving is real at fixed length. With a length control such as steering, 4-bit might recover the saving.

## 8-Bit KV Cache Gives No Energy Gain Under mlx-lm 0.32
### Evidence
Experiment 8 Part 4: against 4-bit weights on the same 20 questions, 8-bit KV saved 0.6% per token on PDTR and cost 4.7% more on Zeus. CPU energy per question roughly tripled (58 J against about 20 J). Accuracy was 10/20 against 15/20.
### Counterevidence
20 questions only. A fused quantized-attention kernel could change this.

## Long-reasoning decode cost is set by KV-cache reads, so bandwidth per dollar picks the GPU
### Evidence
Experiment 10: Qwen3-0.6B BF16 on vLLM, MATH L2-4, 4,500 tokens per answer. Throughput per pod fell from about 930 to 525-700 tokens/s as running contexts grew, with memory bandwidth near 79% once preemption was avoided. With max_num_seqs 512 against a 180k-token cache, vLLM preempted and recomputed: compute 100%, bandwidth 47%, no question finished in 32 minutes. Capping running sequences to what the cache holds (40) fixed it. The Mac shows the same limit (Experiment 9: 150-370 tokens/s at about 120 GB/s).
### Counterevidence
Two GPU types, one model and one dataset. Throughput per dollar across GPUs was ranked from specifications, not measured on each.

## Pooled short/long correct answers are confounded with difficulty level
### Evidence
Experiment 10: of the 1,000 shortest correct answers, 59% are Level 2 and 13% Level 4; of the 1,000 longest, 22% Level 2 and 44% Level 4 (all correct: 37% L2, 30% L4). 862 of 934 questions have at least 2 correct answers, so within-question pairs are available to remove this.
### Counterevidence
MATH train Levels 2-4 only, not the paper's GSM8K.
