# When should Qwen spend extra energy reasoning?

On 255 SuperGPQA development questions, answering the most confident quarter immediately reduced GPU energy per question by **21.6%**. On those 63 questions, direct answers were correct 37 times and full 12K reasoning was correct 38 times. The system used one Qwen3.5-9B checkpoint and no router training.

## What the router does

1. Give each question a direct, greedy answer restricted to its valid letters.
2. Subtract the second-highest valid letter log probability from the highest. A small gap indicates uncertainty.
3. Spend up to 12,288 reasoning tokens on the 192 smallest gaps. Replace those answers with fresh one-letter decisions. Keep the 63 most confident answers.

This policy ranks a pool of questions. An assistant handling one request at a time would need an independently calibrated threshold.

## What we measured

One Secure Cloud L40S, vLLM 0.19.1 BF16, batch 64, seed 20261225. GPU board energy includes idle draw during each stage, direct scoring, ranking, reasoning and answer prefill. The plain reference is the most efficient tested plain setting clearing the provisional 54% threshold.

| Policy | Correct | Accuracy | GPU J/question | APJ |
|---|---:|---:|---:|---:|
| Plain 32K thinking | 152/255 | 59.61% | 8,845 | .00006739 |
| Plain 12K thinking | 140/255 | 54.90% | 3,446 | .00015932 |
| Concise-9B at 12K | 138/255 | 54.12% | 3,022 | .00017908 |
| Confidence escalation, 192 of 255 | 144/255 | 56.47% | 2,702 | .00020896 |

The escalation policy delivered **1.31× the plain 12K accuracy per joule**. The 32K model remained more accurate. Of 192 escalations, 114 reached the cap. Every answer was valid.

## What the controls revealed

| Escalations | Answer source | Margin | Untuned RouteLLM BERT | Seeded random |
|---:|---|---:|---:|---:|
| 128, primary | Fixed replay | 117 | 121 | 122 |
| 128, primary | Fresh generation | 121 | 115 | 112 |
| 192, secondary | Fixed replay | 139 | 133 | 131 |
| 192, secondary | Fresh generation | 144 | Unmeasured | Unmeasured |

Cells count correct answers out of 255. At 128 escalations all policies missed 54%. Switching from fixed replay to new generations reversed the ranking. Even with the same seed, 18 of the 61 questions that margin and random both escalated got different letters.

The secondary 192 quota was specified before scoring. We chose to measure margin at that quota after seeing replay. The fresh margin run improved by four correct answers over plain 12K, but all of the net gain came from regenerating the questions both policies sent to reasoning. Keeping the original answers fixed, the router lost one correct answer. **The strongest result is the energy reduction. An accuracy improvement remains unproven.**

## Scope and reproducibility

- Working results omit item 149 post hoc based on an earlier long direct response. Including its isolated measured cost, the router scored 145/256 (56.64%) at 2,951.55 J/question and .00019190 APJ. Plain 12K scored 141/256 (55.08%) at 3,692.24 J/question and .00014917 APJ.
- Costs sum measured stages. The 192 policy uses the first two 64-question groups from the 128 run and a separate third group. One-time failed scoring diagnostics are logged separately. Adding that failed working-screen audit still gives 2,711.97 J/question and .00020823 APJ.
- No holdout or single-request routing claim. The eight-question batch-1 pilot tested plain caps only. The 4B matched comparison and local Concise evaluation remain open.
- See [experiments 7–15](context/EXPERIMENT-LOG.md#experiment-7-seeded-boxed-9b-thinking-baseline), [sources and design](context/LITERATURE.md), [fixed replay](results/cascade-replay.json), [measured controls](results/cascade-measured.json) and [measured extension](results/cascade-extra.json). Per-question traces remain private.
