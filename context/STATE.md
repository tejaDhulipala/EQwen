# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 09:19 UTC

## Threshold and baseline
54% is adjustable, no replacement chosen. Seed 20261225, fixed 256 screen. Working comparison excludes question 149 post hoc. #6 thinking 122/255 (47.84%), full 123/256 (48.05%) at 5905.412 J/question. No separate subset NVML. #5 off 78/255 (30.59%) at estimated 7.56 J/question, full 79/256 (30.86%) at 18.148 J/question. Both fa0c07e, L40S e85dc6a1, batch 64, 32768 output cap.

## Best result so far
No verified APJ improvement. Thinking lost 25 responses to the cap and another 24 to parsing. No tuned decision on the holdout.

## Running now
None

## Cloud resources
Secure L40S rfpbceuuhb3rfk stopped at 05:02 UTC, launched 01:10:35. Estimated 3.86 hours at USD 1.101/h including storage, USD 4.25 spent of USD 15. Approximately USD 10.75 remains. Stop reverified. No persistent volume. Local files include only aggregate summaries for the 32K runs. The 24 unparsed final responses from #6 were on ephemeral storage and cannot be audited. Older greedy outputs are a different run.

## Next steps
The benchmark and training data recommendations are saved in RESEARCH-RESPONSE.md for access outside the chat.
Benchmark choice under discussion. No replacement authorized. Proposed first test is a training-free confidence cascade vs fixed budgets and matched random routing on external development data, followed by frozen transfer checks. Consider When2Call for tool decisions and IFBench for instruction compliance. Keep any SuperGPQA data out of training. New evaluator supports mixed option counts, 17 local tests passed.
bench.py now repairs early EOS, uses cached per-batch readout, and enforces a deterministic one-token structured choice. Reasoning stays seeded. Local checks passed (16 tests, both pinned tokenizers, synthetic 64-row job sequence). No live GPU verification yet.
Private response archives implemented for bench.py and timing.py. Use python3 collect_responses.py with the relative pod run directory and verify each job before stopping. Tested locally with synthetic responses and mock transfer. No live GPU test yet.
Run matched fresh GPU smokes before scaling off-1 and on-N. Inspect early_stops, at_budget, answer_cached_tokens, timing and NVML. Use screen255 for development exclusions. Keep the final 1000 untouched until frozen.

## Open problems
Historical runs predate the one-token rule. Never compare estimated subset energy as evidence of an improvement. A stopped pod may lose its container and accelerator. Repeat comparisons on one verified GPU. Batch 64 research, batch 1 local. Deadline 17:00 UTC. Local .work/data holds splits. Use bash .work/push after each commit.
