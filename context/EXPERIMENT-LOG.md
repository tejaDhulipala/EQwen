# Purpose
The purpose of this file is to log the results of all useful ML experiments to run so they may be analyzed later to design better experiments and techniques

# Format
This is the format required for each logged experiment:
## Experiment N (number increased sequentially from one): (brief, no more than 10-word overview of experiment)
### Experiment (precise description of exactly what was tested and commit commit hash)
### Reasoning for choices (1-4 paragraphs explaining why this experiment was run)
### Results (the experiment outcome, in however much detail is necessary)
### Analysis of Results (1-3 paragraphs explaining what the researcher things these results mean)

# Example
## Experiment 1: YOLO 26s on Video 1 and 2 Positives
### Experiment 
Train a YOLO26s on the positives in videos 1+2 and use video 0 as validation. Commit hash: ebda837
### Reasoning for choices
The YOLO26 family is the best CNN family for the COCO dataset for mAP. I chose small because I wanted something with good performance (not nano), but also something I could iterate quickly. This left me to choose between small and medium. However, small had a similar mAP to medium while being ~4x faster on inference, so I went with it. I chose this training fit to accurately evaluate the model’s ability to generalize. 
### Results
The model peaked at epoch 8 with a mAP of 0.48 and overfit afterwards.
### Analysis of Results
The model starts overfitting very quickly. I think this is because (from analyzing the composition of each video), the different videos have different sizes of starfish. To fix this I should try to train the model on all videos while keeping a validation set.

# Experiment Log

## Experiment 1: Qwen3-0.6B Unrestricted Thinking on GSM8K
### Experiment
Ran the first 16 examples in the GSM8K test split through `Qwen3-0.6B-Q4_K_M.gguf` using llama.cpp `llama-server` 1.2.0 on the Apple M4 Mac mini (16 GB unified memory). Thinking was enabled, reasoning budget was `-1` (unrestricted), and generation limit was `-1` (infinite). The server context size was 8,192 tokens. Each item was sent as an independent request with temperature 0.6, top-p 0.95, and top-k 20. Commit hash: `ea7a24491202df0108794dbdcba8ec7753889dbc`.

### Reasoning for choices
This run measures latency and output length when Qwen3-0.6B is asked to reason through short grade-school math questions with no explicit reasoning or generation budget. The first 16 official GSM8K test items provide answer keys for a preliminary accuracy check. A single resident server keeps model loading out of each per-question latency.

### Results
Model startup to ready: 11.97 s. Inference across 16 requests: 388.19 s (6 min 28.19 s). Total wall time including startup: 400.16 s (6 min 40.16 s). Mean per-question latency: 24.26 s; median: 8.59 s; range: 1.91–94.14 s. Total completion tokens: 38,882 (mean 2,430 per question). Ten of 16 answers matched the GSM8K gold answer (62.5%); three requests were truncated at the 8,192-token context limit and did not return a final answer. Energy was not measured.

Per-item latency (seconds), completion tokens, and outcome:

| Item | Seconds | Completion tokens | Outcome |
|---:|---:|---:|---|
| 1 | 8.77 | 697 | Correct |
| 2 | 3.90 | 591 | Correct |
| 3 | 6.50 | 961 | Correct |
| 4 | 1.91 | 284 | Incorrect |
| 5 | 4.29 | 647 | Correct |
| 6 | 91.48 | 8,099 | Truncated at context limit |
| 7 | 5.92 | 878 | Correct |
| 8 | 15.41 | 2,057 | Incorrect |
| 9 | 92.92 | 8,051 | Truncated at context limit |
| 10 | 9.00 | 1,254 | Correct |
| 11 | 8.41 | 1,215 | Correct |
| 12 | 94.14 | 8,090 | Truncated at context limit |
| 13 | 22.12 | 2,752 | Incorrect |
| 14 | 12.99 | 1,767 | Correct |
| 15 | 3.33 | 507 | Correct |
| 16 | 7.09 | 1,032 | Correct |

The complete record of each original question, gold answer, generated reasoning trace, final response, finish reason, usage, and timing is in [`results/gsm8k16_uncapped.json`](../results/gsm8k16_uncapped.json). The 16 source items are in [`data/gsm8k_test_first16.json`](../data/gsm8k_test_first16.json).

### Analysis of Results
Although there was no explicit output-token cap or reasoning budget, the 8,192-token context window acted as an effective ceiling: items 6, 9, and 12 ended with `finish_reason=length` after about 8,000 completion tokens. Those three items accounted for 278.54 seconds, roughly 72% of inference time. This is a strong preliminary sign that unrestricted thinking can spend a large and highly variable amount of compute on individual problems, but this run does not measure energy and the 16-item accuracy estimate is small and noisy. A follow-up should keep the context size fixed while testing a reasoning budget or a concise-answer policy, then measure energy alongside accuracy.

## Experiment 2: Resume Truncated Traces at 32K Context
### Experiment
Resumed the saved GSM8K items 6, 9, and 12 from their exact 8,192-token text prefixes using Qwen3-0.6B Q4_K_M in llama.cpp 1.2.0 with a 32,768-token context, unrestricted generation (`n_predict=-1`), temperature 0.6, top-p 0.95, and top-k 20. A fresh server re-prefilled the saved text; the KV cache and sampling state were not reused. Commit hash: `ea7a24491202df0108794dbdcba8ec7753889dbc`.

### Reasoning for choices
The first experiment hit its 8,192-token context window on three items before returning final answers. Resuming those prefixes with Qwen3's listed 32,768-token maximum tests whether the model would naturally finish or continue looping when given more context. Since the original live KV cache and RNG state were unavailable, this is a continuation from the same text prefix, not an exact bit-for-bit continuation.

### Results
The three continuations generated 39,083 new tokens and took 1,066.31 seconds of inference (17 min 46.31 s), plus 1.29 s server startup. Items 6 and 9 ended naturally after 9,438 and 5,069 additional tokens, but both answers were wrong: item 6 answered $12.53 (gold $64), and item 9 answered 275 (gold 45). Item 12 generated 24,576 additional tokens, reached the 32,768-token context limit, and still had no final response. Its tail repeated “Wait, no!”; the trace had previously derived 694 (the gold value) but then questioned and contradicted that result.

Full stitched traces and original questions are in [`results/gsm8k16_continuation_traces.md`](../results/gsm8k16_continuation_traces.md); raw continuation metadata is in [`results/gsm8k16_continuations_32k.json`](../results/gsm8k16_continuations_32k.json).

### Analysis of Results
Giving the prefixes more context did not rescue the two naturally terminating runs: both eventually answered incorrectly after thousands more tokens. Item 12 is clear evidence of a reasoning loop persisting through the model's full 32,768-token context. These are only three selected cases, and fresh sampling means they do not establish what the exact original trajectories would have done, but they show that the 8,192-token truncations were not merely hiding three imminent correct answers.

## Experiment 3: BF16 Qwen3-0.6B MATH-500 energy baseline
### Experiment
The [approved protocol](../experiments/math500_mlx/PROTOCOL.md) uses one MLX-LM draw per question in the fixed order. A closing tag is injected after 8,192 reasoning tokens if needed. Both transitions receive the same boxed-answer prefix and up to 2,048 answer draws. The user selects the stopping point by time and completed count. The base commit is ea7a24491202df0108794dbdcba8ec7753889dbc with uncommitted sources under experiments/math500_mlx. Each launch archives its sources and the pinned dependency lock in a session snapshot.

### Reasoning for choices
This establishes a reference for comparing test-time brevity methods on identical problem IDs. Divide accuracy by mean gross request joules, including wrong answers. The meter integrates estimated CPU, GPU and ANE power over individual request windows. No scoring is allowed without validated continuous powermetrics data.

### Results
- [First launch](../results/math500_mlx/20261229T211158.880246Z) paused before scoring. All 40 startup samples contained rail data, but the launch-time bracket was 453 ms wide. The updated helper emits an uptime timestamp immediately before invoking sudo. No benchmark question was generated.
- [Second launch](../results/math500_mlx/20261229T211428.748417Z) paused the same way with a 441 ms bracket. The updated marker did not help because sudo and powermetrics take roughly 0.4 s to start. No benchmark question was generated.
- Meter fix, before any scored question. The stream origin now comes from sample receipts and the one-second dates in the stream, still requiring a bracket of 50 ms or less. Offline tests with simulated streams recovered the known origin within the stated uncertainty. The old helper also left powermetrics running after a session ended, so the helper now serves one session per launch and says when to press Ctrl-C.
- Live meter checks, no benchmark questions. The first attempt anchored correctly but hit a false stall error from publishing startup samples one at a time, now fixed. The second (.work/math500/meter_check_20261229T140432) failed its r² threshold, 0.68 against 0.8, with a 22 ms shift. GPU power stays near 2.5 W for about 250 ms while the clock ramps to 13.5 W, which the pulse model ignored. On the same capture GPU utilization fits at r² 0.997 and -13 ms, and falling-edge power at 0.992 and -9 ms. The criterion was revised after seeing this capture, so it does not count as a pass. The runner now requires a fresh pass in every session before loading the model. Shifting the capture by 100 ms or more in either direction is rejected.
- [Third launch](../results/math500_mlx/20261229T221307.120868Z), 2026-12-29 14:13 local, after the user's go-ahead. Another account's media analysis processes had been using over one CPU core until shortly before launch, then dropped to 0%. Process load above 15% CPU is sampled every 30 s to .work/math500/load_20261229T221307.csv so later contamination can be identified. It paused at the alignment gate before the model loaded. No benchmark question was generated. Utilization passed on fresh data (-21 ms, r² 0.998). The falling-edge power test failed (-15 ms, r² 0.78) because GPU power moved between about 3 W and 14 W within fully busy pulses. The power test now checks when the GPU draws power, not how much. Both saved captures pass it and shifts of 110 ms or more are rejected, but a fresh pass is still required.
- [Fourth launch](../results/math500_mlx/20261229T222537.167070Z), 2026-12-29 14:25 local, batch size 1. The meter connected at 14:30. The alignment gate passed on fresh data with criteria fixed beforehand: utilization -5 ms, r² 0.998, and power presence +3 ms, r² 0.970. All preflight checks passed and scoring began. Another account's photo analysis had exited before launch. When active it added roughly 0.2 W of CPU power in short samples. Heavy background processes are sampled every 30 s to .work/math500/load_*.csv. Paused after 104 s of scoring with four questions complete and the fifth interrupted. One valid 62 ms meter sample was delivered 210 ms late and tripped a 150 ms delivery limit. Other deliveries stayed near 12 ms, so the clock had not drifted. Photo analysis was also active again by 14:34. The meter rules now count late samples and long intervals and reserve faults for drift, stalls, or intervals over 500 ms. In simulated streams both benign cases kept the exact mean power and all four real faults were caught. The changed source hash rules out a resume, so the next launch starts from question 1 with the same order and seeds. These four answers were not graded or inspected and are excluded.
- [Fifth launch](../results/math500_mlx/20261229T223814.082837Z), 2026-12-29 14:38 local, batch size 1, from question 1. Launched at the user's direction with another account's photo analysis running at about 86% of a CPU core. Short samples put its cost near 0.2 W, about 4% of the 5.1 W GPU draw seen in warmups, so gross energy may read slightly high. The load log records when it is active. Paused at 15:04 after 21 complete questions, four of them forced, when a meter sample arrived 1.34 s late. The meter reader shared a process with inference and stalled by up to about 0.4 s whenever MLX held the interpreter, notably at prompt prefill, and heavy system activity under swap coincided with the last delay. Each stall also stretched the next powermetrics interval, but clock alignment stayed steady for the whole run. The raw log was growing at 1.7 GB per hour, enough to fill the 13 GB of free disk before 500 questions. The reader is now a separate process, raw data is gzipped as written, and samples are held in compact arrays. The next launch starts from question 1 with the same order and seeds. These 21 answers were not graded and are excluded.
- [Sixth launch](../results/math500_mlx/20261229T231319.758711Z), 2026-12-29 15:13 local. Stopped by the researcher in preflight, before scoring, for a full code audit. The separate reader held worst delivery to 38 ms. The audit fixed a status-file race between two threads, drift and delay limits that a busy Mac or slow drift could trip, a stale FIFO blocking relaunch, and the unhandled loss of a terminal. Runs should start inside tmux, detached from the app.
- Rehearsal, unscored. The real model with a simulated meter handled an ordinary stop, meter loss mid-question, resume and terminal loss. Accepted tokens matched the fifth launch exactly on questions 1 to 3, including the resumed retry. The grader accepted all 500 reference answers and rejected 311 altered integers.
- [Seventh launch](../results/math500_mlx/20261229T232258.864596Z), 2026-12-29 15:22 local, from question 1, batch size 1, in tmux session math500. Launched without waiting for background load to clear. Finished 21:05 Pacific at 300 questions with no fault.
  - [Report](../results/math500_mlx/20261229T232258.864596Z/report-001/summary.md). Correct 207/300 (69.0%, 95% CI 63.6 to 74.0). Mean 440 J per question (394 to 488). 638 J per correct answer, or 1.57 correct per kJ. Valid energy and a readable box on 300/300.
  - Reached the 8,192-token reasoning cap: 62/300 (20.7%). These used 53% of the energy and scored 14/62 (22.6%), against 193/238 (81.1%) for the rest. Five also reached the answer cap.
  - The user chose to end this run at 300 questions, before any score was viewed. While questions 291 to 295 or so ran (about 20:54 to 21:01 Pacific), the researcher tested a second energy reader and a helper script on the same Mac. That used a little CPU, so energy for those questions may read slightly high. Positions 1 to 100, used for the quantization comparison, were finished hours earlier.
  - Password-free IOReport counters agreed with powermetrics on live load. GPU energy differed by 0.2% and CPU by 0.1% over 45 s. They are a backup and serve unscored tests only.

### Analysis of Results
BF16 accuracy of 69.0% on 300 questions is usable as a descriptive baseline. The 440 J per question covers CPU, GPU and ANE only. A 2026-12-30 offline audit located 405 IOReport reads in `.work/math500/meter_compare.json`. Their monotonic midpoints span 44.89 s inside question 295 (118.02 s), averaging 2.99 W on DRAM. No complete BF16 request has DRAM coverage.

The questions that reached the reasoning cap used 53% of the energy and were right 22.6% of the time. This makes early stopping the most promising next method. Capped questions are also harder, so the gap does not show that cutting them shorter would leave accuracy unchanged.

## Experiment 4: Qwen3-0.6B 4-bit MATH-500 run, stopped at 45 questions
### Experiment
The [plan](../experiments/math500_quant/PROTOCOL.md), written before scores were viewed, was 4-bit and then 8-bit on positions 1 to 100 of the Experiment 3 order, with the same prompts, seeds, sampler and caps. Weights are the mlx-community 4-bit and 8-bit files, group size 64. The base commit is ea7a24491202df0108794dbdcba8ec7753889dbc with uncommitted sources under experiments/math500_quant, archived in the session snapshot.

### Reasoning for choices
The user asked for both precisions on the first 100 questions, paired with BF16. Decode is limited by memory bandwidth, so smaller weights should cut time and energy per token. Whether they cut energy per correct answer depends on accuracy and trace length.

### Results
- [4-bit run](../results/math500_mlx_4bit/20261230T050908.399374Z/) launched 2026-12-29 21:09 Pacific. The user stopped everything at 45 completed questions, about 21:50 Pacific. The interrupted question is saved as partial. 8-bit never started and no BF16 rerun was started.
- Paired result on positions 1 to 45, with energy from CPU, GPU and ANE only:

| | BF16 | 4-bit |
| --- | --- | --- |
| Correct | 31 | 30 |
| J per question | 449 | 446 |
| J per correct answer | 651 | 669 |
| Tokens per question | 3,906 | 5,207 |
| J per token | 0.115 | 0.086 |
| Seconds per question | 69.5 | 49.4 |
| Reached the reasoning cap | 10 | 16 |

- Paired energy difference, 4-bit minus BF16: -3 J per question (95% bootstrap interval -107 to +101). Accuracy differed on 11 questions, 6 favoring BF16 and 5 favoring 4-bit (exact McNemar p = 1).
- An interim look at 29 questions, at the user's request, showed 20 correct for each. It did not set the stopping point.
- **Memory energy was missed.** powermetrics on this Mac reports CPU, GPU and ANE only, so the joules in Experiments 3 and 4 exclude DRAM. The researcher noticed DRAM counters at about 21:00 Pacific and did not raise it until the user questioned the 4-bit saving.
  - IOReport showed DRAM at about 3.0 W for BF16 (45 s) and 2.9 W for 4-bit (19 s). Its accuracy is unverified.
  - A once-a-second log (.work/math500/dram_20261230T054519.csv) began partway through question 42. It gives 2.75 W on questions 43 and 45 (88 s each), 2.4 W on question 44 (2 s), and 0.04 W over the final idle window.
  - Earlier 4-bit questions and all BF16 questions lack complete DRAM data. See Experiment 3 for the partial capture.

### Analysis of Results
The comparison is inconclusive. 4-bit used about 25% less compute energy per token, but its answers were about 33% longer here, which cancelled the saving per question. With 45 single-sample questions, the longer traces could be sampling noise.

DRAM power is similar for both precisions while 4-bit finishes sooner, so counting DRAM would favor 4-bit. Applying the short DRAM readings to the request times gives roughly 657 J (BF16) and 582 J (4-bit) per question. That is an extrapolation and should not be reported as a result. The next energy run must record DRAM throughout.

## Experiment 5: PDTR and Zeus energy pilot with quantized KV
### Experiment
2026-12-30. Base ea7a24491202df0108794dbdcba8ec7753889dbc plus uncommitted [pilot code](../experiments/energy_pilot/). Five minutes unloaded idle and two ungraded questions per arm, positions 1 and 2 in the frozen order. Native BF16 versus group-64 affine 4-bit weights with 4-bit group-64 KV from prefill. One resident model at a time, v1 draws and budgets. Record PDTR and zeus-apple-silicon 1.1.0 cumulative CPU, GPU, DRAM and ANE. [Artifacts](../results/energy_pilot/20261230T1109Z/).
### Reasoning for choices
The user requested a small pilot before implementing v2. Use matched prompts and seeds. Compare gross request joules per sampled token including control draws, with injected and discarded tokens excluded from the denominator. Include their work and prefill in the cost.
### Results
The user started a timed pause for 59 selected processes across both accounts at 01:09 Honolulu. The eight-hour timer ends at 09:09 Honolulu. First five minutes averaged 2.195 W PDTR. XProtectRemediator was active at 63–100% CPU in the first five load snapshots (0–120 s). Preserve this capture as a disturbed baseline. Repeat the full five minutes after the scan ends.
The [repeat and model report](../results/energy_pilot/20261230T1109Z/REPORT.md) includes 300 one-second idle intervals with PDTR 2.004 W and Zeus CPU + GPU + DRAM + ANE 0.0205 W. Both model arms completed. BF16 produced 1,405 sampled tokens, 4-bit produced 20,480. BF16 then 4-bit gross PDTR was 201.74 then 189.99 mJ/token (5.82% saving). Zeus was 113.27 then 106.24 (6.20%). DRAM was 40.85 then 16.88 mJ/token. Both 4-bit outputs degenerated into repetition and hit both caps.
### Analysis of Results
Idle-adjusted savings were −0.88% PDTR and +6.10% Zeus. Timing sensitivity crosses zero on PDTR. The early matched 512-token diagnostic suggests a larger difference but lasts only 2.66 s on 4-bit. Two prompts cannot establish general efficiency or isolate KV quantization from weight quantization. Investigate the failed outputs before scaling.

## Experiment 6: BF16 vs 4-bit weights + 4-bit KV at exactly 2,048 tokens
### Experiment
2026-12-30, 01:40 Honolulu. Base ea7a24491202df0108794dbdcba8ec7753889dbc plus uncommitted [runner](../experiments/energy_pilot/fixed2048.py) and [report script](../experiments/energy_pilot/fixed2048_report.py). MATH-500 positions 1 and 2, one request per question per arm, order BF16, 4-bit, 4-bit, BF16. Same prompts, seeds and sampler. Each request samples exactly 2,048 tokens. Stop tokens are recorded, fed back and ignored. Energy covers prefill plus decode, excluding load, warm-up and 12 s settling. [Artifacts](../results/energy_pilot/fixed2048-20261230T1139Z/), [preflight](../results/energy_pilot/fixed2048-preflight-20261230T1137Z/).
### Reasoning for choices
The user asked for equal output length, with only two tests. Experiment 5 compared 1,405 with 20,480 tokens, so context length was confounded with precision.
### Results
| Per request | BF16 | 4-bit weights + KV | Saving |
|---|---:|---:|---:|
| PDTR, J | 479.0 | 246.3 | 48.6% |
| Zeus CPU + GPU + DRAM + ANE, J | 258.6 | 144.4 | 44.2% |
| Zeus DRAM, J | 89.9 | 25.3 | 71.9% |
| Zeus GPU, J | 163.9 | 90.5 | 44.8% |
| Zeus CPU, J | 4.8 | 28.7 | about 6 times higher |
| Seconds | 30.6 | 11.5 | 62.4% |
| PDTR average, W | 15.7 | 21.4 | |

Savings per question were 48.1% and 49.0% on PDTR, 43.4% and 44.9% on Zeus. Shifting PDTR by -1 to +2 s gives 46.0 to 51.8%. Including 5 s of idle on each side and subtracting 2.004 W idle gives 44.9%. The preflight pair (question 1) gave 48.4% and 43.9%.

Records note, 2026-12-30: the runner and meter were edited for Experiment 7 after this run. The exact run-time versions were rebuilt and verified against the manifest SHA-256 hashes, and saved in each run's sources/ folder. The report was re-run with the generalized script and reproduced every number above.

Both 4-bit outputs degenerated ("is, is, is" and "Okay1111"). BF16 reached its first stop token at 880 and 951 tokens, then continued past it.
### Analysis of Results
At equal length the energy saving is large, repeatable and well outside the timing sensitivity. It is a saving for equal computation, not for equal quality: the 4-bit text was useless, so energy per correct answer is unsupported. Two questions, one machine state, neither meter calibrated. Experiment 4 used 4-bit weights without KV quantization and scored about the same as BF16, which points to KV quantization from the first token as the likely cause. That is untested. The higher CPU energy is unexplained.

### CPU follow-up (unscored diagnostic, 2026-12-30)
[cpu_diag.py](../experiments/energy_pilot/cpu_diag.py), 1,024 tokens on "What is 1 + 1?", Zeus only, no PDTR. Single runs except 4-bit default (two).

| Condition | tok/s | CPU W | P cluster W | E cluster W | CPU ms/token | GPU W | DRAM W |
|---|---:|---:|---:|---:|---:|---:|---:|
| BF16 | 70 | 0.17 | 0.05 | 0.12 | 10.4 | 5.24 | 2.97 |
| 4-bit weights + KV | 188 | 2.60 | 2.56 | 0.04 | 4.6 | 7.6 | 2.28 |
| 4-bit, taskpolicy -b | 56 | 0.16 | 0.03 | 0.13 | 21.5 | 0.70 | 0.77 |
| BF16, taskpolicy -b | 71 | 0.15 | 0.05 | 0.11 | 12.6 | 5.36 | 3.01 |

The extra CPU power is our own inference process on the performance cluster, not background work. 4-bit uses less CPU time per token. Background priority moved it to the efficiency cluster, but GPU power also fell and speed dropped 3.4 times. Zeus energy fell from about 66 to 29 mJ/token there. Whole-machine energy was not measured, and longer runtime adds idle energy. Experiment 4 (4-bit weights, BF16 KV) averaged 1.11 W CPU on powermetrics against 0.51 W for BF16, on the same 45 questions.

## Experiment 7: BF16 vs 4-bit weights with BF16 KV at exactly 2,048 tokens
### Experiment
2026-12-30, 01:58 Honolulu. Same runner, questions, seeds, sampler and ABBA order as Experiment 6. The second arm is mlx-community group-64 4-bit weights with the native BF16 KVCache (checked per block). The meter now also logs Zeus performance cluster, efficiency cluster and GPU SRAM, plus process CPU time per request. [Artifacts](../results/energy_pilot/fixed2048-w4-20261230T1158Z/), including a per-second [timeseries.csv](../results/energy_pilot/fixed2048-w4-20261230T1158Z/timeseries.csv).
### Reasoning for choices
The user dropped KV quantization after Experiment 6 produced gibberish and extra CPU power, and asked for every power channel to check for anomalies.
### Results
| Per request, 2,048 tokens | BF16 | 4-bit weights | Saving |
|---|---:|---:|---:|
| PDTR, J | 476.1 | 234.2 | 50.8% |
| Zeus CPU + GPU + DRAM + ANE, J | 256.3 | 130.9 | 48.9% |
| GPU, J | 162.5 | 92.2 | 43.3% |
| DRAM, J | 89.8 | 29.9 | 66.7% |
| CPU, J | 4.0 | 8.8 | -120% |
| Seconds | 30.5 | 12.0 | 60.5% |
| tok/s | 67.1 | 170.1 | |

Mean watts BF16 vs 4-bit: PDTR 15.60 vs 19.45, CPU 0.13 vs 0.73 (P cluster 0.02 vs 0.65, E cluster 0.11 vs 0.08), GPU 5.33 vs 7.66, DRAM 2.94 vs 2.49, ANE 0, GPU SRAM about 0. Process CPU time 10.7 vs 5.0 ms/token.
Checks: PD0R and VD0R x ID0R matched PDTR within 0.01% (same sensor family, not independent). PSTR read 3 to 8% lower, consistent with its lag. Zeus covered 61.8% (BF16) and 62.3% (4-bit) of PDTR above the 2.004 W idle. Load snapshots showed only the runner. Per-question PDTR savings 50.6% and 51.0%. Shifting PDTR -1 to +2 s gives 48.9 to 53.4%. Idle-subtracted 49.4%, with 5 s padding 48.4%.
Outputs were coherent. 4-bit first emitted a stop token at 1,078 on question 1 and none on question 2. BF16 did so at 880 and 951.
### Analysis of Results
At equal work, 4-bit weights alone save about half of measured energy, slightly more than 4-bit weights + 4-bit KV (48.6%) at this length, without broken text. The CPU increase is real but is about 4% of 4-bit PDTR energy. No channel behaved anomalously. About 38% of the power above idle is outside Zeus coverage in both arms and remains unattributed. Two questions, forced equal length, so this says nothing about accuracy per joule.

## Experiment 8: Overnight precision benchmark (Parts 1-4) and Part 5 residual collection
### Experiment
Launched 2026-12-30 03:09 Honolulu, after user approval, in tmux session `overnight`. Base ea7a24491202df0108794dbdcba8ec7753889dbc plus uncommitted [code](../experiments/overnight/). [Artifacts](../results/overnight/20261230T1309Z/). The manifest records source hashes, instrument scope and the pre-registered Part 4 rule.
- Parts 1-3: MATH-500 positions 1-100, frozen order and seeds, v1 decoding (8,192 reasoning cap, forced answer, 2,048 answer cap, batch 1). BF16, 4-bit and 8-bit group-64 weights with BF16 KV, interleaved per question, rotating through all six arm orders. All three models stay resident.
- Part 4: 4-bit weights + 8-bit KV from the first token, positions 1-20. Skip unless energy per sampled token is at least 10% lower than plain 4-bit on both meters, correct count no more than 2 below, and no degenerate answer (16 or fewer distinct tokens in the last 512). Continue to 100 if it passes.
- Part 5: MATH train (7,493 with a boxed answer, 0 overlap with MATH-500), sha256-keyed order with seed 42, 8 answers per question, BF16, sampler as Parts 1-3, up to the 32,768-token context, 2,048 answer cap. Batched lockstep with a 40k-token KV budget and park/re-prefill. Saves residuals (embedding + 28 blocks) at the final thinking token and the last prompt token, plus text, grade and timings. Runs until the user stops it.
- Energy: SMC PDTR at 10 Hz (internal DC estimate) and Zeus CPU/GPU/DRAM/ANE/P-cluster/E-cluster at 1 Hz, with temperatures and fan logged at 1 Hz. Fail closed: no record without full coverage. Preflight per arm and 300 s idle at start, after Parts 1-3 and at the end.
- The background-app pause runs until 16:43 Honolulu. No forced cooldowns; cool at 90 C or a macOS thermal limit.
### Reasoning for choices
The user asked for an Experiment 4-style comparison with full energy domains, then data for an efficiency-steering direction (Zhao et al. 2025), 32k context so verbose answers are included. Interleaving is a one-time allowance from the user to match machine conditions across arms. Codex was out of credits and agy is not installed, so the researcher wrote the code. A separate Claude reviewer found 6 must-fix issues, all fixed and re-tested in smoke runs (.work/overnight-smoke-*) before launch.
### Results
Parts 1-4 finished 10:19 Pacific (08:19 Honolulu) with no faults, restarts or cooldowns. The hottest sensor stayed mostly at 70-76 C, peaking at 89 C on 4-bit question 11 and 82.7 C in Part 4. Idle PDTR was 2.08 W at start, 2.05 W after Parts 1-3 and 2.06 W at the end. Numbers below are PDTR (SMC DC estimate, not wall power) and include idle. [Summary JSON](../results/overnight/20261230T1309Z/report_parts1_4.json), produced by [report.py](../experiments/overnight/report.py).

| Arm | Correct | Tokens per question | Hit 8k cap | PDTR J per question | PDTR mJ per token | PDTR J per correct | Zeus J per question | DRAM J per question | Seconds per question |
|---|---|---|---|---|---|---|---|---|---|
| BF16 | 73/100 | 3,897 | 22 | 1,197 | 307 | 1,639 | 635 | 206 | 68 |
| 4-bit weights | 62/100 | 5,225 | 36 | 1,018 | 195 | 1,643 | 536 | 132 | 48 |
| 8-bit weights | 76/100 | 3,893 | 23 | 923 | 237 | 1,214 | 473 | 130 | 45 |
| 4-bit + 8-bit KV (positions 1-20) | 10/20 | 4,110 | 5 | 769 | 187 | 1,537 | 427 | 74 | 30 |

Paired against BF16 on the same 100 questions, with 95% bootstrap intervals over questions:
- 4-bit weights. Energy per token: PDTR saving 36.5% [34.7, 38.4], Zeus 37.1%. Energy per question: PDTR saving 14.9% [2.2, 25.5], Zeus 15.6%. Accuracy -11 points [-20, -2]; 17 questions only BF16 got right, 6 only 4-bit got right. One degenerate answer.
- 8-bit weights. Energy per token: PDTR saving 22.8% [20.4, 25.5], Zeus 25.4%. Energy per question: PDTR saving 22.9% [10.0, 34.6], Zeus 25.4%. Accuracy +3 points [-5, +11]; 8 only BF16, 11 only 8-bit.
- Part 4 was skipped by the pre-registered rule after 20 questions. Against 4-bit on the same 20, it saved 0.6% per token on PDTR and used 4.7% more on Zeus, and got 10 correct against 15. CPU energy per question was 58 J against about 20 J for 4-bit, the same CPU cost seen in Experiment 6.
### Analysis of Results
8-bit weights dominate. They keep BF16 accuracy and token counts, cut energy per question by about 23% on both meters, and are about 34% faster. 4-bit weights save the most per token, but the model writes about 34% more tokens and is less accurate, so energy per correct answer is unchanged from BF16 (1,643 against 1,639 J). Per-token savings alone overstate the benefit of aggressive quantization. 8-bit KV gives no energy gain on this stack, because mlx-lm's unfused quantized-attention path moves the cost to the CPU. All figures come from 100 questions on one machine with one seed per question. The accuracy intervals are wide.
Part 5 started 10:19 Pacific and was stopped by the user at 11:26, after 2 questions (16 answers, 1/8 correct on each) and a third partly done. Throughput was about 3 questions per hour: the lockstep batch shrinks as short answers finish, leaving long answers at batch 1-2. The hottest sensor spiked to 97-98 C at batch 8, the fan stayed near minimum, and one cooldown ran. Rereading the paper showed the steering direction is built from GSM8K, not MATH train. The Part 5 data is kept but is not usable for within-question contrasts.


## Experiment 9: Steering-data collection on MATH train Levels 2-4 (8-bit weights, continuous batching)
### Experiment
Launched 2026-12-30 12:08 Pacific (10:08 Honolulu) in tmux session `steer`, via [run.sh](../experiments/steer_collect/run.sh). [Code](../experiments/steer_collect/). [Artifacts](../results/steer_collect/20261230T2008Z/). It replaces Experiment 8 Part 5.
- Data: MATH train Levels 2, 3, 4, rotating one question at a time (L2, L3, L4, ...). Within each level the order is a fixed sha256 shuffle without replacement: 1,348 per level, 4,044 in all. Runs until the user stops it.
- Generation: 8 answers per question. 8-bit group-64 weights, BF16 KV, thinking mode, temperature 0.6, top-p 0.95, top-k 20, no reasoning cap up to 32,768 tokens total, answers capped at 2,048 tokens after </think>.
- Random draws: each answer has its own seed. Draws are Gumbel-max with noise from a hash of (seed, draw index, token id), so they don't depend on which other answers share the batch. Against mlx-lm's sampler over 20,000 draws: same support, total-variation distance 0.016 (sampling noise).
- Saved per answer: residual stream at 29 points (embedding plus 28 block outputs, before the final norm, float32) at the final reasoning token (fed just before </think> was sampled) and at the last prompt token. Also text, token ids, grade, finish type and timings.
- Scheduling: mlx-lm 0.32.2 BatchGenerator (continuous batching) with a residual hook. BatchKVCache pads every row to the longest, so there are three lanes by length: under 2,048 tokens (up to 8 rows), 2,048-8,192 (up to 4) and 8,192 and up (up to 2). Rows move between lanes with their cache. A padded-cache budget of 44,000 tokens parks rows (cache dropped, re-prefilled later). At most 4 questions are in flight.
- Thermal: pause at 95 C or a macOS thermal limit, resume at 80 C. The meter logs temperature only; there is no energy claim from this run.
### Reasoning for choices
Rereading Zhao et al. (2506.15647, Section 4.2): the direction is built from GSM8K, pooling 1,000 shortest and 1,000 longest correct paths, not from MATH train. The user chose MATH Levels 2-4 for length spread, with within-question contrast as the primary analysis to remove the difficulty confound (pooled selection takes short answers from easy questions and long ones from hard questions). Experiment 8 showed 8-bit weights match BF16 accuracy and length and run about 34% faster. Measured decode throughput is limited by KV memory bandwidth: at 1k context, 111 tok/s at batch 1, 356 at batch 8 and about 400 at batch 16-32; at 4k, about 150 from batch 4 up; at 12k, 45-57; at 24k, about 30. Hence the length lanes and small batches for long rows.
Checks before launch: the hooked residuals equal a plain KVCache forward on the same tokens (relative difference 0.0); an answer's first 64 tokens are identical alone and in a ragged batch of 4. Smoke runs at two memory budgets (.work and scratch) exercised moves, parks, the context limit, natural closes and grading. Tokens matched until the first numerical near-tie (token 500-1,200 for long answers), caused by BF16 rounding differences between batch shapes and between re-prefill and incremental decode. So answers are reproducible only given the same schedule; across schedules they are matched in distribution.
### Results
Restarts, all in the same folder. Finished questions are kept and skipped on restart; questions in flight are redone with the same seeds. Each restart writes a manifest-restart-*.json with new source hashes.
- 12:44 Pacific: admission changed from a fixed 44k padded-token budget to measured memory: MLX active memory at most 9.5 GB (Metal recommended working set 11.45 GB), system free memory plus MLX buffer cache at least 1.5 GB to admit, park below 0.75 GB, hard cap 80k padded tokens. Lane A rows reserve their length plus 512 instead of 2,048. Throughput went from 80-115 to about 175-260 tok/s, because short rows now run alongside long ones. Questions kept at this point: 0-4.
- 12:44-12:47: the meter refused to start over its own earlier files, so no temperature reading for about 2.5 minutes. The macOS thermal-limit check stayed active. Fixed by moving the old meter folder aside; run.sh now does this itself.
- 12:47-12:51: hottest-sensor readings reached 96.3 and 101.2 C. The sensor is read at 1 Hz and checked every 2 s, so spikes overshoot a 95 C trigger. 12:51 restart: trigger 90 C, resume 78 C, checked every second, adjustable at run time with OUT/thermal.json. The user's cap is 95 C.
- 13:12: throughput fell to 50-75 tok/s. With at most 4 questions in flight, all four were down to long answers and the short lane sat empty. The user then said brief spikes are fine and to keep modifying for throughput. STOP was set to drain the in-flight questions.
- 13:17: the collector died with a Metal out-of-memory error (free memory 0.22 GB). The cause was the researcher's own GPU tests, a sampler check and a smoke run, started alongside the live run. Questions 5, 8 and 9 in flight were lost; the 7 finished questions were kept. Rule from now on: no GPU work alongside a live collection.
- 13:21 restart with three changes. (1) Up to 16 questions in flight; a new question opens whenever lane A has a free slot that no waiting row can use. (2) Pause only if the hottest sensor stays at or above 97 C for 10 s, or macOS reports a thermal limit. (3) Faster sampler: top 20 by probability, then the top-p prefix within them, then Gumbel noise hashed at those token ids. It matched the full-vocabulary sampler on 99.2% of 23,600 draws; the rest differ by BF16 tie handling at the top-p cutoff. Sampling time fell from 5.7 to 3.2 ms per batch-8 step. Questions 0-7 used the full-vocabulary sampler. Long-lane caps were raised to 6 rows (2k-8k) and 3 rows (8k and up). First minutes: 240-370 tok/s.
Running.
### Analysis of Results
The GPU produced about 30 times the Mac's question rate per hour of wall time for $3.81, but the data cost 1.6 times what the 9-question Mac sample predicted, because answers on this rotation average 4,500 tokens and decode cost grows with context. On a 0.6B model the attention cache, not the weights, sets the cost of long reasoning: running sequences, not batch size, limit throughput.
The dataset supports both planned analyses. 862 within-question pairs remove the difficulty confound that pooled selection carries, and the pooled extremes are well separated (at most 865 versus at least 4,987 reasoning tokens). The pooled extremes are still confounded with level: the 1,000 shortest correct answers are 59% Level 2 and 13% Level 4, the 1,000 longest 22% Level 2 and 44% Level 4 (all correct answers: 37% L2, 30% L4), so the within-question contrast should remain the main analysis. These residuals come from BF16 weights in transformers; the Mac collects 8-bit. Keep the two pools separate, and measure how much the direction changes between them before steering the 8-bit model with a BF16 direction.

## Experiment 10: GPU (vLLM, BF16) generation of steering data, 1,000 questions
### Experiment
Running since 2026-12-30 23:23 UTC (1:23 pm Honolulu) on a RunPod community RTX 3090 ($0.22/hr), pod `mraknuio6qsysz`. Commit 02769f7. Code: [experiments/runpod_gen](../experiments/runpod_gen/) (gen.py on the pod; watch.sh, grade_extract.py and rent.sh on the laptop). Output on the laptop: results/runpod_gen/exp10-podA/ (raw/ parts copied from the pod, graded/ per part: grades.jsonl, resid_final.npy, resid_prompt.npy, index.json).
- Data: [questions.jsonl](../experiments/runpod_gen/questions.jsonl) (sha256 f011cd06…), MATH train Levels 2-4 in the Experiment 9 rotation order, questions n = 0-999, prompt_ids fed directly.
- Model: Qwen/Qwen3-0.6B BF16, revision c1899de289a04d12100db370d81485cdf75e47ca, vLLM 0.36.0, torch 2.14.0+cu130.
- Sampling: 8 answers per question, each its own request; temperature 0.6, top-p 0.95, top-k 20, min-p 0, no penalties; reasoning seed n*8+i+1, answer seed +10,000,000. Phase 1 stops at </think> (151668), EOS or the 32,768-token context; phase 2 continues from prompt + reasoning + </think> with at most 2,048 answer tokens (Mac answer cap), stopping at EOS.
- Scheduling: 12 questions in flight, at most 40 running sequences (max_num_seqs), prefix caching, max_model_len 32,768, gpu_memory_utilization 0.92 (KV cache 179,712 tokens).
- Laptop: grading with the project grader (report._grade, as in Experiments 3, 4 and 9); BF16 residual streams by teacher-forced transformers forward on the laptop RTX A500, correct answers only, same 29-point layout as Experiment 9 (embedding + 28 block outputs, before the final norm) at the final reasoning token and the last prompt token.
- Limits set by the user: $2.00 total RunPod spend (balance 4.4804 at start; watcher terminates at spend >= $1.97), 10 hours (watcher deadline 2026-12-31 08:10 UTC), target 1,000 questions. Pod self-stop backstop at 07:15 UTC.
### Reasoning for choices
The Mac collects about 30 questions an hour (Experiment 9). Decoding a 0.6B model with long reasoning is limited by reading the KV cache (114,688 bytes per token), so throughput per dollar scales with memory bandwidth per dollar. The RTX A5000 and 3090 rank best on RunPod; the 3090 was the cheapest available. 1,000 questions give about 1,000 within-question short/long pairs and a pool of several thousand correct answers from which the pooled 1,000 shortest and 1,000 longest (Zhao et al. Section 4.2) are true extremes rather than a median split.
Two-phase generation applies the Mac's 2,048-token answer cap during generation, so runaway answers after </think> cost nothing extra and the data match Experiment 9's limits.
### Results
Finished 2026-12-31 06:44 UTC (8:44 pm Honolulu). **934 of the 1,000 target questions, 7,472 answers, 6,256 correct (83.7%), 6,256 BF16 residual pairs** (final reasoning token and last prompt token, (k, 29, 1024) float32). Total RunPod spend **$3.81** (balance 4.4804 to 0.6707), $0.01 over the user's final $3.80 limit (see problems). No duplicate questions. Missing: n = 475-566 range, 66 questions (the middle of the order, where the two pods met), 12 of which pod B generated but which were lost at termination.
- Pods: A RTX 3090 ($0.22/hr) did 485 questions ascending from 0; B RTX 3090 Ti ($0.27/hr, from 00:26 UTC) did 449 kept (461 generated) descending from 999. Combined about 1,200-1,550 tokens/s; per pod 525-930 tokens/s, falling as contexts grew. 33.7M tokens generated, 36,100 per question (4,500 per answer), against the 22,400 estimated from the Mac's first 9 questions. The user raised the cap from $2.00 to $3.80 at 00:05 UTC when the measured cost made 1,000 questions impossible at $2.
- Accuracy by level: L2 91.3%, L3 84.3%, L4 75.3%. Finish: 7,436 EOS, 36 at the 32,768 context limit (no answer). 45 questions had no correct answer.
- Steering data: 862 questions have at least 2 correct answers (within-question short/long pairs); median gap between a question's longest and shortest correct reasoning is 2,420 tokens. Pooled: correct reasoning lengths have median 1,646 tokens; the 1,000 shortest are at most 865 tokens and the 1,000 longest at least 4,987 (maximum 30,354).
- Files on the laptop: results/runpod_gen/exp10-podA/ (761 MB) and exp10-podB/ (707 MB), each with raw/ (gzip JSONL parts: token ids, text, finish, seeds, gpu) and graded/part-*/ (grades.jsonl, resid_final.npy, resid_prompt.npy, index.json mapping rows to [n, i]).
Problems, in order (all reported to the user as they happened):
- Broken RTX 5090 pod ($0.11) and a vLLM preemption thrash on the first 3090 run ($0.12, max_num_seqs 512 against room for about 40 sequences; fixed with 40) are described above. rent.sh misread the SSH port as empty and rejected two working A4500 pods; fixed.
- The laptop slept from about 01:50 to 04:57 UTC despite the keep-awake hold. The pods kept generating, but nothing was copied or balance-checked for three hours, and pod A's watcher hung on a dead SSH connection. Fixed by restarting it and putting timeouts on all its network calls. Because a bound write had failed during that time, the two pods briefly disagreed on the split point; the write order produced an overlap rather than a gap, and it was corrected before either pod reached it.
- At $3.69 both pods were set to finish in-flight questions and start no new ones (drain.sh, to avoid losing in-flight work at the cap). Pod A reached its watcher's $3.77 trigger at 06:40 and was terminated. Pod B's watcher could not reach the RunPod API or the pod (network timeouts on the laptop side), so its balance read failed, its cap check did not fire, and it could not copy B's last part. The researcher terminated pod B by hand at 06:44 at $3.81 total. Design fault: each watcher terminated only its own pod, and a failed balance read skipped the cap check instead of stopping.
- **Fill-in run (user approved, $0.45 cap), 2026-12-31 07:23-08:55 UTC:** pod C `kmvb9rk8ig2vsx`, RTX 3090 $0.22/hr, ran only the 66 missing questions (gen.py --only missing_exp10.json). 61 finished before its watcher hit the cap; 5 remain missing (n = 545, 548, 554, 557, 566). Cost $0.437 (balance 0.6707 to 0.2337), including about $0.09 for an RTX 4090 that the GPU poll rented and that the rent.sh port check then rejected after about 8 minutes (the 4090 should not have been in the fallback list for this budget). Watcher fixes before this run: a failed balance read three times in a row stops the pod, the cap stops every Experiment 10 pod, and the final copy is retried up to 8 times (it succeeded first time). Output results/runpod_gen/exp10-podC/ (89 MB).
- **Last 5 (user asked; $0.15 cap set by the researcher), 2026-12-31 08:59-09:13 UTC:** pod D `48icdvry5o1vct`, RTX 3090 $0.22/hr, questions 545, 548, 554, 557, 566 (missing_exp10b.json). All finished; the pod wrote DONE and its watcher terminated it. Cost $0.067. Output results/runpod_gen/exp10-podD/.
- **Final totals across pods A-D: all 1,000 questions** (n 0-999, no duplicates), 8,000 answers, 6,652 correct (83.2%), 6,652 BF16 residual pairs, 920 questions with at least 2 correct answers. Pooled: the 1,000 shortest correct answers have at most 853 reasoning tokens, the 1,000 longest at least 5,335. Total RunPod spend for Experiment 10: $4.31 ($3.81 main run + $0.44 fill-in + $0.07 last 5). Data 1.6 GB in results/runpod_gen/exp10-pod{A,B,C,D}/.
### Analysis of Results
Pending.
