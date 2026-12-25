# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 10:55 UTC

## Threshold and baseline
54% is adjustable, no replacement chosen. Seed 20261225, fixed 256 screen. Working comparison excludes question 149 post hoc. #6 thinking 122/255 (47.84%), full 123/256 (48.05%) at 5905.412 J/question. No separate subset NVML. #5 off 78/255 (30.59%) at estimated 7.56 J/question, full 79/256 (30.86%) at 18.148 J/question. Both fa0c07e, L40S e85dc6a1, batch 64, 32768 output cap.

## Best result so far
No verified APJ improvement. Thinking lost 25 responses to the cap and another 24 to parsing. No tuned decision on the holdout.

## Running now
None

## Cloud resources
RunPod billing USD 4.24766 through the previous stop, USD 10.75 remains. Secure L40S rfpbceuuhb3rfk stopped, no persistent volume. Experiment 6 raw outputs were lost before archiving was introduced.

## Next steps
Boxed protocol and strict smoke gate ready, 18 tests pass. Both pinned tokenizers give IDs 32–41 after the literal cue. First experiment must be seeded 9B thinking. Run a full 64-question development smoke at 32768 and inspect archives, NVML, timing, cache, caps and repairs. Then screen255 plus separate item149 for descriptive 256 totals. Follow with matched direct inference. Collect each via python3 collect_responses.py. No deadline, user unavailable until 05:00 Hawaii. See AGENTS.md for optimization constraints.

## Open problems
No new GPU verification yet. Historical runs predate the one-token rule. Never compare estimated subset energy as evidence of improvement. Stopped pods can lose their container and accelerator. Repeat paired comparisons on one verified GPU. Batch 64 research, batch 1 local. Local .work/data holds splits. Use bash .work/push after each commit.
