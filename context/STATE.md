# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 10:51 UTC

## Threshold and baseline
54% is adjustable, no replacement chosen. Seed 20261225, fixed 256 screen. Working comparison excludes question 149 post hoc. #6 thinking 122/255 (47.84%), full 123/256 (48.05%) at 5905.412 J/question. No separate subset NVML. #5 off 78/255 (30.59%) at estimated 7.56 J/question, full 79/256 (30.86%) at 18.148 J/question. Both fa0c07e, L40S e85dc6a1, batch 64, 32768 output cap.

## Best result so far
No verified APJ improvement. Thinking lost 25 responses to the cap and another 24 to parsing. No tuned decision on the holdout.

## Running now
None

## Cloud resources
Secure L40S rfpbceuuhb3rfk stopped at 05:02 UTC, launched 01:10:35. Estimated 3.86 hours at USD 1.101/h including storage, USD 4.25 spent of USD 15. Approximately USD 10.75 remains. Stop reverified. No persistent volume. Local files include only aggregate summaries for the 32K runs. The 24 unparsed final responses from #6 were on ephemeral storage and cannot be audited. Older greedy outputs are a different run.

## Next steps
Researcher 3 takes over now. First rerun plain Qwen3.5-9B thinking on SuperGPQA. No rerun started yet. The user removed the deadline and expects to be unavailable until 5 AM Hawaii time. Continue independently within the existing budget.
1. Review primary sources and log before implementation. Replace the current Answer cue and single-letter instruction in bench.py with the boxed protocol in AGENTS.md. Verify exact tokenizer boundaries, mixed option counts, seeded reasoning, early EOS, cap and natural transitions. Existing structured choices, prefix caching and private archiving passed local checks only.
2. On verified Secure Cloud hardware, smoke-test 64 development questions at 32768 before scaling. Require zero invalid letters, check early_stops, at_budget, cache reuse, timing, NVML and saved traces. Run the fixed screen comparison excluding 149 (screen255), disclose the exclusion and preserve full-set reporting. Keep the final 1000 untouched. Collect and verify private responses locally via python3 collect_responses.py before stopping. Then measure matched direct inference.
3. SuperGPQA remains the metric. Use only the calibrated Nemotron-Crossthink and SCP-378k mix for training and tuning. Review strategies before choosing. See AGENTS.md for mandatory router comparisons and permission to build on Concise-9B. RESEARCH-RESPONSE.md contains earlier alternatives.

## Open problems
No new GPU verification yet. Historical runs predate the one-token rule. Never compare estimated subset energy as evidence of improvement. Stopped pods can lose their container and accelerator. Repeat paired comparisons on one verified GPU. Batch 64 research, batch 1 local. Local .work/data holds splits. Use bash .work/push after each commit.
