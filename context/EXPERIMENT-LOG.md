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
Log experiments under this heading

## Experiment 1: Plain 9B thinking disabled
### Experiment
d8e28f4, screen seed 20261225, 256 questions, 9B 100%, 4B 0%. L40S, BF16 vLLM 0.19.1, 64 concurrent sequences, greedy, 8192 max tokens, direct letter. GPU UUID and NVML endpoints in results/9B-screen-off-8192.json.
### Reasoning for choices
Establish the direct response cost and whether a single letter without thinking clears 54%.
### Results
82/256 (32.03%), 7.946 J/question, 0.040313 APJ. No invalid or truncated responses.
### Analysis of Results
Direct answers fall far below threshold on the screen. The result does not establish how well explicit reasoning with thinking disabled performs.

## Experiment 2: Plain 9B greedy thinking screen
### Experiment
d8e28f4, identical to experiment 1 except enable_thinking=True and no token confidence requested. 9B 100%, 4B 0%. 256 questions, L40S e85dc6a1, 8192 token maximum.
### Reasoning for choices
Measure the second plain baseline under matched greedy decoding before selecting a policy.
### Results
13/256 (5.08%), 1979.883 J/question, 0.00002565 APJ, 1485.72 seconds. Mean 6983.6 tokens. 169 length stops, 161 without a closing thinking tag. 53 of 87 normal stops failed strict parsing.
### Analysis of Results
This configuration failed. Some traces loop and some normally stopped replies contain explanatory prose before a final standalone letter rejected by the original parser. Preserve this score, improve the parser consistently and check decoding and runtime before drawing conclusions. No qualifying baseline.

## Experiment 3: Local inference batch timing
### Experiment
b4105d3, timing.py, L40S e85dc6a1, 9B 100%, 4B 0%. Fixed groups of 64 through 1 in descending order within a single vLLM engine. Greedy direct answers on all 256 screen items. Separately force exactly 96 thinking tokens on each of the first 64 screen prompts for throughput only. Endpoints in results/timing.jsonl.
### Reasoning for choices
Estimate how smaller batches affect research time for a local deployment. Fixed prefixes hold decode work constant even if reasoning loops.
### Results
|Batch|Direct accuracy|Direct J/q|Direct s|Prefix J/q|Prefix s|Time vs 64|
|---|---|---|---|---|---|---|
|64|32.03%|8.16|6.06|25.67|5.02|1.00|
|32|32.03%|8.34|6.16|36.96|7.38|1.47|
|16|32.03%|8.65|6.45|56.26|11.77|2.35|
|8|31.64%|9.36|7.31|96.98|21.03|4.19|
|4|32.03%|11.32|9.45|180.35|40.09|7.99|
|1|32.03%|29.28|24.92|706.19|141.86|28.27|

Prefixes have no answer, accuracy or APJ. All direct results fall below threshold.
### Analysis of Results
At 2,000 tokens per question, estimated 1,000-question times are 27, 40, 64, 114, 218 and 770 minutes respectively. These single-pass projections include prompt processing in the measured rate and omit startup. Long-context costs and early stops may change them. See issue #1 for the decision. Batch-1 savings must be measured separately on matched runs.

## Experiment 4: Seeded sampled 9B direct baseline
### Experiment
a21e3805ca2179d9c29899731c0b2d868af1910c, plain thinking disabled, L40S e85dc6a1 vLLM BF16 batch 64. Fixed screen 256, engine and sampling seed 20261225. Temperature 1, top-p 0.95, top-k 20, presence penalty 1.5, 8192 token cap. 9B 100%, 4B 0%. Full direct smoke passed.
### Reasoning for choices
Measure direct responses with reproducible sampling under the shared model-card reasoning settings.
### Results
| Sample | Correct | Accuracy | Mean output tokens | J/question | APJ | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Full run (primary) | 79/256 | 30.86% | 4.79 | 27.706 | 0.011138 | 22.36 |
| Excluding question 149 (post hoc) | 78/255 | 30.59% | 2.00 | ≈7.90 | ≈0.0387 | ≈6.03 |

Question 149 was correct and used 715 tokens. Each other reply used two tokens. Neither sample had invalid or truncated replies. See results/9B-b64-screen-off-8192.json for the measured full run.

**Estimates (≈)** remove the time after the last short answer finished. In sampleoff.log, vLLM reported cumulative output rates of 87.63 tokens/s at 255 completions and 55.29 at 256. Retaining overhead gives 22.3636 − (1225/55.29 − 510/87.63) ≈ 6.03 seconds. The matching 9B batch-64 direct smoke run at the 8192 cap used 517.379 J in 1.54765 seconds (334.3 W), with two tokens per reply. Assuming that average power gives ≈7.90 J/question and ≈0.0387 APJ. NVML recorded only full-run endpoints. The estimate includes concurrent work on question 149 and cannot establish the energy of a separate 255-question run.
### Analysis of Results
Below threshold. The single long answer accounted for 58% of generated tokens and its energy is included. Remeasure with the same increased cap as the next thinking baseline. The 8192 thinking smoke had 35 length stops so it did not advance.

## Experiment 5: Matched 32K plain 9B thinking off
### Experiment
fa0c07e, 9B 100%, 4B 0%, fixed screen seed 20261225, batch 64, vLLM 0.19.1 BF16, L40S e85dc6a1. No prefix caching, general reasoning sampler (temperature 1, top-p 0.95, top-k 20, presence penalty 1.5), engine and sampling seed 20261225. Output cap 32768, model context 36864. Both full smoke batches checked.
### Reasoning for choices
Match the longer thinking baseline and updated parser. Prompt requests one letter. The full measured run includes all 256 responses.
### Results
| Sample | Correct | Accuracy | Mean output tokens | J/question | APJ | Seconds |
|---|---:|---:|---:|---:|---:|---:|
| Full run (primary) | 79/256 | 30.86% | 3.53 | 18.148 | 0.017005 | 14.89 |
| Excluding question 149 (post hoc) | 78/255 | 30.59% | 2.00 | ≈7.56 | ≈0.0405 | ≈5.91 |

Question 149 was correct and used 394 tokens. All other replies used two tokens. Neither sample had invalid or truncated replies. Ordered IDs, counts, correctness and the scoring code hash were verified. See results/9B-b64-screen-off-32768.json for the measured full run.

**Estimates (≈)** use the matched 32K direct smoke batch as a proxy. The vLLM progress log jumped from 222 to 256 completions, so the time at 255 cannot be recovered as in experiment 4. All 64 smoke replies used two tokens. Assuming identical per-question costs gives 483.682/64 ≈ 7.56 J/question, 1.48451 × 255/64 ≈ 5.91 seconds and (78/255)/(483.682/64) ≈ 0.0405 APJ. Prompt lengths and scheduling can differ. Accuracy and token counts are exact for the subset. NVML measured only the full screen and smoke batch separately.
### Analysis of Results
Accuracy agrees with experiment 4. The long reply was shorter, so energy is sensitive to a single outcome even with seeds fixed. Differences in timing, context and engine configuration prevent attributing the energy change to the output limit.

## Experiment 6: Seeded plain 9B thinking baseline at 32K
### Experiment
fa0c07ebe625b6fcdecc3020fff5cee4a06276db, 9B 100%, 4B 0%. Same vLLM 0.19.1 BF16 session, prompt, parser, L40S e85dc6a1, batch 64, screen and sampler as experiment 5. Thinking enabled, 32768 output tokens, no intervention at the cap. Engine, sampler and screen seed 20261225. Full-batch smoke completed before launch.
### Reasoning for choices
Establish the requested baseline regardless of the provisional threshold. Shorter caps frequently interrupted reasoning. The 32K cap follows general model-card guidance. Alibaba's exact SuperGPQA procedure remains unverified.
### Results
| Sample | Correct | Accuracy | J/question | APJ |
|---|---:|---:|---:|---:|
| Working comparison excluding question 149 (post hoc) | 122/255 | 47.84% | unavailable | unavailable |
| Full measured screen | 123/256 | 48.05% | 5905.412 | 0.00008136 |

Question 149 was correct in both modes and used 7536 thinking-mode output tokens. The outlier was identified from direct generation. Its GPU energy cannot be isolated from concurrent requests. The measured run took 4966.83 seconds and averaged 13411.66 output tokens. Results in results/9B-b64-screen-on-32768.json. Local and remote split hashes, ordered IDs, full and subset counts, code hash and NVML delta verified.

On the 255 shared items, both modes were correct on 51, only thinking on 71, only direct on 27, and neither on 106. Of 49 invalid responses counted wrong, 25 reached the cap before closing the thinking block and 24 stopped normally without a parseable choice. There were 84 valid incorrect answers.
### Analysis of Results
Thinking gained 17.25 percentage points on the working subset. The full measured run used substantially more energy than direct generation and fell below the provisional target. The measured score includes format failures. The one-token final-answer requirement arrived during this run and applies prospectively to both modes. No local-use claim or holdout evaluation.

Post-run diagnostic. The parser accepted 207/256 responses, 123 correct (59.42% conditional accuracy). That denominator selects for completion and format compliance, so it cannot replace the measured score. A score rounding to 58.2% requires 149/256, or 26 additional correct responses. Even if all 24 normally stopped invalid responses were correct, that alone would yield at most 147/256 (57.42%). Only aggregate results were retained locally, so the 24 responses cannot be independently rescored from the saved files.

## Experiment 7: Seeded boxed 9B thinking baseline
### Experiment
0a4113301ad4e68a8ab867b19b487386bd4de4db, Qwen3.5-9B c2022362 100%, 4B 0%, vLLM 0.19.1 BF16 on Secure L40S 2fe3b69a. Fixed seed 20261225 for screen, engine and sampling. Temperature 1, top-p .95, top-k 20, presence 1.5, 32,768 reasoning tokens. Boxed instruction followed by a single greedy structured choice with no penalties. Batch 64 in fixed groups with prefix caching, reset at job boundaries. Meter includes all answer prefill. Full smoke passed with 64 valid choices.
### Reasoning for choices
Establish the requested seeded baseline independently of any threshold change. In experiment 6, unfinished reasoning and rejected free text counted as failures. The new protocol asks for a letter even after a cap. The prompt, scheduling, cache and physical card also changed.
### Results
| Development sample | Correct | Accuracy | J/question | APJ | Seconds | Caps |
|---|---:|---:|---:|---:|---:|---:|
| Working, excluding 149 post hoc | 152/255 | 59.61% | 8845.424 | 0.00006739 | 9229.64 | 40 |
| Full, including isolated 149 | 153/256 | 59.77% | 9071.496 | 0.00006588 | 9452.23 | 40 |

All 256 valid, zero premature EOS repairs. Working mean 15,784.76 generated tokens including the letter. Answer pass reused 433,488 of 4,088,555 input tokens. Natural closes yielded 143/215 correct and caps 9/40. These groups ran concurrently and have no separate energy measurement.

The 255 working items ran as 64+64+64+63. Item 149 was excluded based on historical direct output length and measured alone with the same engine limit. Full totals sum the two NVML deltas and durations. This includes an isolated request and does not estimate four full batches. Summaries in results/9B-single-b64-{screen255,item149}-on-32768.json. Verified checksums and counts of both private archives (510+2 records), token IDs, ordered questions, scores, endings and energy.
### Analysis of Results
The working score exceeds the provisional 54% threshold. Keep it unchanged. This is a development baseline, with no holdout or batch-1 conclusion. Changes from experiment 6 cannot be attributed to formatting alone. Only paired measurements on this card will be used to assess efficiency.

## Experiment 8: Matched direct 9B structured choices
### Experiment
7c10125, benchmark unchanged from 0a4113301ad4e68a8ab867b19b487386bd4de4db. Same Qwen3.5-9B (100%, 4B 0%), L40S 2fe3b69a, vLLM BF16, batch 64, seed, cache reset and group boundaries as #7. Thinking disabled, direct letter instruction and one greedy, penalty-free valid choice from the first token. Full direct smoke passed.
### Reasoning for choices
Measure direct inference under the same answer constraint as thinking and include all prompt processing. Keep the same fixed exclusion despite eliminating the possibility of long direct outputs.
### Results
| Development sample | Correct | Accuracy | J/question | APJ | Seconds |
|---|---:|---:|---:|---:|---:|
| Working, excluding 149 post hoc | 83/255 | 32.55% | 7.811 | 0.041671 | 6.180 |
| Full, including isolated 149 | 83/256 | 32.42% | 7.869 | 0.041203 | 6.284 |

Every question returned one valid letter. Zero invalid or truncated. No reasoning, caps or repairs. As in #7, sum measured NVML deltas for 255 and the isolated item for descriptive full totals. The separate 0.103 s measurement is especially sensitive to meter resolution. Verified private archive counts (255+1), checksums, IDs, choices, answer scores and energy. See results/9B-single-b64-{screen255,item149}-off-1.json.
### Analysis of Results
Thinking gained 84 answers and lost 15 on the working screen, with 68 both correct and 88 both wrong. Direct inference is far below 54%, so its high APJ does not qualify. The 32K thinking baseline remains the reference pending the prespecified shorter budget comparison.

## Experiment 9: Plain 9B with 12,288 reasoning tokens
### Experiment
84c1869, bench.py unchanged since 0a41133. Same Qwen3.5-9B (100%, 4B 0%), BF16 vLLM 0.19.1, L40S 2fe3b69a, batch 64, order, boxed protocol, seed 20261225 and sampler as #7. Only the reasoning limit changes. Smoke passed 64/64 valid with 36 caps and 0 premature EOS.
### Reasoning for choices
The 12K comparison was fixed from Lorup Figure 3 before seeing the 32K result. A shorter plain setting that clears 54% competes directly for baseline status. Use measured generations at each cap, counting prefill, answer work and idle draw.
### Results
| Development sample | Correct | Accuracy | J/question | APJ | Seconds | Caps |
|---|---:|---:|---:|---:|---:|---:|
| Working, excluding 149 post hoc | 140/255 | 54.90% | 3446.090 | 0.00015932 | 3299.30 | 136 |
| Full, including isolated 149 | 141/256 | 55.08% | 3692.245 | 0.00014917 | 3521.90 | 136 |

Zero invalid or premature EOS. All responses verified locally (510+2 records), including 68/136 correct after a cap and 72/119 after a natural close on the working screen. Mean 9727.82 tokens there, 734,976 of 2,544,129 answer prefill tokens cached. See results/9B-single-b64-{screen255,item149}-on-12288.json. Full totals sum two metered jobs as in #7.
### Analysis of Results
Relative to #7 on the 255 items, 137 correct in both, 100 wrong in both, 15 losses and 3 gains. Accuracy fell 4.71 points. Mean tokens fell 38.37% and energy fell 61.04%, giving 2.364 times the APJ. The difference between token and energy reductions may reflect the cost of a few long requests per batch and cache reuse. No batch-1 inference from this result. This plain setting clears the provisional threshold by just 0.90 points and becomes the reference. Its loss is substantial and no stretch-goal success is claimed.

## Experiment 10: Concise-9B plus a fixed 12,288-token limit
### Experiment
a98065da2a0cb3557b60a3198ae134008e3466ca, bench.py unchanged since 0a41133. Boesgaard/Concise-9B 88182c975524d20422ed31422bb7a92ac5606543 100%, parent and 4B 0%. Repackaged via prepare_concise.py for the parent language-only vLLM path. Identical payload SHA256 dfdffb8e8843cc9a09dfb230b2bc01e3bcc4e9482fe004b419ea510d4d8ba767, all 427 text tensors. See LITERATURE.md for 48 source dtype differences and README checksum. Same L40S 2fe3b69a, vLLM 0.19.1 BF16, batch 64, prompt, tokenizer, sampler, seed 20261225, group boundaries and 12288 budget as #9. Full smoke passed with 16 caps and all 64 valid.
### Reasoning for choices
Evaluate the prespecified checkpoint plus fixed budget against the most efficient qualifying plain setting. The hypothesis is that shorter reasoning before the cap can improve energy efficiency even at the same maximum length. No fitting or tuning.
### Results
| Development sample | Correct | Accuracy | J/question | APJ | Seconds | Caps |
|---|---:|---:|---:|---:|---:|---:|
| Working, excluding 149 post hoc | 138/255 | 54.12% | 3021.936 | 0.00017908 | 3179.67 | 67 |
| Full, including isolated 149 | 139/256 | 54.30% | 3137.416 | 0.00017306 | 3289.51 | 67 |

Zero invalid and zero premature EOS. 110/188 natural and 28/67 capped correct on the working set. Mean 7555.68 generated tokens there, 903,936 of 1,990,165 answer prefill tokens cached. Verified private archives (510+2 records), questions, letters, statuses and NVML endpoints. See results/Concise-single-b64-{screen255,item149}-on-12288.json. As in #7, full totals include an isolated request.
### Analysis of Results
Versus #9, the working screen had 113 correct in both, 90 wrong in both, 25 gains and 27 losses. Accuracy fell 0.78 points, mean generated tokens fell 22.33% and measured J/question fell 12.31%. APJ rose 12.41%. One fewer correct would miss the provisional threshold. Neither equivalence nor a twofold improvement over the qualifying plain baseline is established. Local transfer requires a separate paired measurement.

## Experiment 11: Paired batch-one plain budget feasibility
### Experiment
5f556f9d5d55974e8fb1a45027361533282c1048. Qwen3.5-9B 100%, 4B 0%. First eight seed-20261225 validation items, fixed in advance. Separate batch-1 screen smoke passed at each cap. Same L40S 2fe3b69a, BF16, vLLM 0.19.1, boxed protocol and seeded sampler as #7 and #9. Max sequences one, one question per call. Same engine, 32768 first, prefix cache reset between jobs.
### Reasoning for choices
Check whether shortening reasoning saves GPU energy when requests arrive alone. The budget permits only a feasibility sample. Do not reuse these eight rows for independent confirmation.
### Results
| Reasoning limit | Correct | Accuracy | J/question | APJ | Seconds | Caps |
|---|---:|---:|---:|---:|---:|---:|
| 32768 | 4/8 | 50% | 99277.87 | 0.000005036 | 2638.42 | 0 |
| 12288 | 4/8 | 50% | 72059.92 | 0.000006939 | 1919.82 | 5 |

Zero invalid letters or premature EOS. Both archives verified with 16 records each. Mean output tokens 13988.875 and 10238.875. Answer prefill reused 111408/113415 and 80784/83420 tokens. Results in results/9B-single-b1-local8-on-{32768,12288}.json.
### Analysis of Results
The same four items were correct under both caps. Measured GPU J/question fell 27.42% on these eight requests. This small sample cannot establish accuracy retention or general energy savings. Neither setting cleared 54% on these eight. Keep local results separate from the development screen.

## Experiment 12: Raw routing confidence audit failed
### Experiment
84d3b1b, cascade.py cd50436. After full smokes, scored the working development set and isolated item 149 with direct Qwen3.5-9B (100%, 4B 0%) and untuned RouteLLM BERT. Batch 64, L40S 2fe3b69a, vLLM 0.19.1, structured one-token choices, raw top-two log probabilities. No escalation launched.
### Reasoning for choices
Verify that the score gap measures the confidence of the actual chosen letter before using it for allocation. Keep any failed attempt.
### Results
One of the 255 working answers differed from the highest reported raw score. Both were legal choices. All 256 answers valid, zero truncation, no reasoning. Direct alone 81/255 (31.76%), 8.357 J/question, 0.038008 APJ. Full with separately metered 149, 81/256 (31.64%), 8.390 J/question, 0.037711 APJ. BERT scores required an additional 306.995 J and isolated 25.895 J. Private archives verified (510+2 direct records and 255+1 router records), including the problematic row. Summaries in results/route-*.json.
### Analysis of Results
Two choices differed from #8. The sampler defaults to raw probabilities before logit processors. The precise cause of the discrepancy is unconfirmed. Repeat with processed probabilities, recheck all scores and retain this cost in the project ledger. No selection based on these outputs.

## Experiment 13: Direct confidence escalation replay versus equal-quota controls
### Experiment
3423387d5b09c7fc4ad64392e448d14bb79d58e8. Qwen3.5-9B answers 100%, 4B 0%. Fresh direct and router scores after both 64-item smokes passed. Same L40S 2fe3b69a, batch 64, seed 20261225, greedy constrained one-token choices, processed top-two log probabilities. Defer smallest gaps. Controls use seeded random ranks and untuned RouteLLM BERT GPT-4 augmented (86237e3d), highest class-zero scores first. All methods start with direct on all questions. Substitute #9's 12288-thinking answers at fixed quotas. No fitting or threshold search.
### Reasoning for choices
Can a model tell when it needs extra reasoning? Allocate 128 slots for the primary replay, with 64 and 192 as prespecified secondary comparisons. Score the same potential outcomes for each selector. Keep score differences separate from a change in generation due to regrouping. This is a pooled quota experiment, with no single-request claim.
### Results
All answers valid, zero premature EOS. Direct 81/255 (31.76%), 7.739 J/question, 0.04104 APJ. RouteLLM adds 337.204 J total. Both ranking and random selection are included in the common measured direct stage. Extra generation cost is **estimated** at the full #9 mean of 3446.090 J per escalation. APJ below is estimated throughout. Counts, full metrics and meter endpoints in results/cascade-replay.json. Private response checksums, model scores, ranks, argmax and IDs verified.

| Defer | Selector | Working correct | Accuracy | Est. J/q | Est. APJ | Full accuracy | Full est. J/q | Full est. APJ |
|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 64 | Margin | 104 | 40.78% | 872.64 | .0004674 | 41.02% | 1128.92 | .0003633 |
| 64 | RouteLLM | 100 | 39.22% | 873.96 | .0004487 | 39.06% | 870.68 | .0004486 |
| 64 | Random | 100 | 39.22% | 872.64 | .0004494 | 39.06% | 869.31 | .0004494 |
| 128 | Margin | 117 | 45.88% | 1737.54 | .0002641 | 46.09% | 1990.45 | .0002316 |
| 128 | RouteLLM | 121 | 47.45% | 1738.86 | .0002729 | 47.27% | 1732.20 | .0002729 |
| 128 | Random | 122 | 47.84% | 1737.54 | .0002753 | 48.05% | 1990.45 | .0002414 |
| 192 | Margin | 139 | 54.51% | 2602.44 | .0002095 | 54.69% | 2851.97 | .0001918 |
| 192 | RouteLLM | 133 | 52.16% | 2603.76 | .0002003 | 51.95% | 2593.72 | .0002003 |
| 192 | Random | 131 | 51.37% | 2602.44 | .0001974 | 51.56% | 2851.97 | .0001808 |

Working results exclude question 149 post hoc. For full totals, apply the 255-item cutoff strictly to isolated 149, charge separately metered direct and any BERT work plus #9's isolated thinking cost if deferred. One extra escalation can materially change the totals. The abandoned #12 score audit is separately recorded, excluded from steady-state policy costs.
### Analysis of Results
At 128, the margin policy lost to both controls. It gained 48 and lost 12 versus direct. A uniformly random 128-item selection matches or beats its net gain with exact probability 0.107 on these fixed outcomes. The seeded draw was unusually strong (upper tail 0.0105). At 192, margin gained 72 and lost 14 versus direct, just one net correct below #9. This secondary result suggests confidence can be more useful for identifying a small group safe to answer immediately than for selecting half the workload for reasoning. It does not establish measured savings or generalization. Fresh regrouped runs may change the answers.

## Experiment 14: Measured half-budget escalation reverses the replay ranking
### Experiment
3423387d5b09c7fc4ad64392e448d14bb79d58e8. Reuse #13's verified direct and router stages and charge them to each policy. Fresh thinking on exactly the 128 highest-ranked items in screen order (64+64), resetting prefix cache before each policy. Same #9 Qwen3.5-9B 100%, 4B 0%, hardware, seed and reasoning path including verified full 12288 smoke. Order margin, random, RouteLLM. BERT is a classifier only. Audit via f45617b.
### Reasoning for choices
A replay controls candidate answers but cannot measure actual selected generation cost. The primary quota was set at two full batches before routing scores. Test the same ranking rules with new generations and account for every stage.
### Results
| Policy | Correct | Accuracy | J/q | APJ | Caps | Full correct | Full accuracy | Full J/q | Full APJ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Margin | 121/255 | 47.45% | 1840.25 | .00025785 | 82 | 122/256 | 47.66% | 2092.76 | .00022772 |
| RouteLLM | 115/255 | 45.10% | 1911.17 | .00023597 | 87 | 115/256 | 44.92% | 1903.83 | .00023596 |
| Random | 112/255 | 43.92% | 1805.90 | .00024321 | 67 | 113/256 | 44.14% | 2058.53 | .00021443 |

All 255 get direct inference. 127 direct answers retained (49.80%) and 128 replaced (50.20%). No malformed answers or EOS repairs. Verified all three private archives of 256 records each, rankings, ordered IDs and NVML deltas. Results in results/cascade-measured.json. Working excludes 149 post hoc. Full sums include separate #13 scoring for 149 and its isolated #9 thinking measurement if selected (margin and random). They describe the component costs. Each policy includes the entire 1973.525 J direct stage and its ranking work. RouteLLM adds 337.204 J. No model load costs in steady-state comparisons, consistent with plain. #12 is an independent failed diagnostic and counted in rental time.
### Analysis of Results
No primary policy reaches 54%. Margin gains 50 and loses 10 relative to direct, compared with 42 and 8 for RouteLLM, 42 and 11 for random. In #13 replay, margin trailed random by 5. In fresh runs it led by 9. Of 61 questions escalated by both, the two fresh runs differed on 18 letters. Margin got 35 correct there and random 29. Six of the nine net wins therefore arose on questions with identical routing decisions. Different request groups can change outputs under a fixed seed. These runs cannot identify the causal advantage of margin routing. The 192 quota was prespecified for replay. After seeing it, use the remaining budget for an exploratory physical check of margin only, retaining these primary results.

## Experiment 15: Escalate three quarters by direct answer uncertainty
### Experiment
8ee3fcf39b861943b03cde148c8d1c22b7e60a14. extra_quota.py and audit_cascade.py at f45617b. Same #13–14 9B (100%, 4B 0%), L40S 2fe3b69a, batch 64, seed 20261225, 12288 reasoning and verified smoke path. After observing #13, measure the secondary 192 margin quota. Charge all #13 direct scoring, the two #14 margin thinking batches, and a fresh third disjoint batch of ranks 129–192. Preserve screen order within each tier, reset prefix cache before the third group and charge selection inside its meter. No reroll or label-based allocation.
### Reasoning for choices
Test whether avoiding reasoning on only the most confident quarter can retain accuracy while reducing measured GPU energy. The budget permitted a physical extension of the margin policy alone. Retain both controls at 192 as fixed-outcome replay only and all three primary 128 measurements.
### Results
| Sample | Correct | Accuracy | J/question | APJ | Escalations |
|---|---:|---:|---:|---:|---:|
| Working, excluding 149 post hoc | 144/255 | 56.47% | 2702.41 | .00020896 | 192 |
| Full, including isolated 149 | 145/256 | 56.64% | 2951.55 | .00019190 | 193 |

All 255 received direct inference, with 63 answers retained (24.71%) and 192 replaced (75.29%). 114 reasoning caps, zero premature EOS, zero invalid answers. Measured components 1973.525 + 467291.187 + 219850.374 = 689115.086 J in 2573.12 s on the working set, including all scoring, ranking and answer prefill. These are summed stage measurements with jobs separated in time. Including the failed #12 working direct and BERT audit as one-time overhead gives 2711.97 J/question and .00020823 APJ. Full totals apply the same working cutoff to isolated 149, adding its measured direct and thinking costs. Verified 128 new private records and disjoint selections. See results/cascade-extra.json.
### Analysis of Results
Against #9, measured working energy fell 21.58% and APJ rose 31.16%. There were 25 gains and 21 losses. Among the 63 retained direct answers, 37 were correct versus 38 from #9. Among the 192 sent to thinking by both, 107 fresh responses were correct versus 102 in #9. Thus the apparent four-answer gain came from regenerated answers. Holding #9 outcomes fixed gave 139/255 versus 140/255. This supports an exploratory efficiency result and does not establish improved accuracy. The full-set APJ ratio was 1.286. No twofold gain, held-out confirmation or batch-1 routing result.

### Rental-time reconciliation through experiment 15
The earlier pod was billed USD 4.24766 for approximately 3h 52m. Experiments 1–6 account for 1h 53m in saved timing summaries. Its remaining 1h 58m includes setup, smoke tests, diagnostics, cancelled work and gaps. Precise attribution is unavailable. The second pod ran 10:55:48–20:07:48 UTC (9h 12m). Its non-overlapping job summaries total 7h 30m of experiment stages and 1h 15m of smokes. The other 27 minutes cover startup, transitions, verification and gaps. Reused stages were counted once in wall time. Expected total rental cost including storage is about USD 14.39, pending billing lag. GPU energy metrics use NVML endpoints, independent of rental time.
