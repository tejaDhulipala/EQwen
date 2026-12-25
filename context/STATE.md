# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 15:37 UTC

## Threshold and baseline
Provisional 54%. #9 plain 9B 12288 now qualifies at 140/255 (54.90%), 3446.09 J/question, APJ 0.00015932. Full including separately metered 149, 141/256 (55.08%), 3692.24 J/question. Fixed exclusion post hoc. Seed 20261225, L40S 2fe3b69a b64.

## Best result so far
#9 vs #7 plain 32768 (59.61%, 8845.42 J/question) gives 2.364x APJ but loses 4.71 points. #8 direct below threshold. No local or holdout claim.

## Running now
Launched Concise b64 smoke-on-12288 at 15:36:56 UTC on zndqo80dgyix6o GPU 2fe3b69a, conciseSm3.log. Benchmark unchanged from 0a41133. Check via bash .work/show3 conciseSm3 and .work/verify3.

## Cloud resources
Secure L40S zndqo80dgyix6o started 10:55:48 UTC, expected USD 1.101/h. Prior billing USD 4.24766. Local emergency guard 19:25:48 UTC, stop sooner after verified response collection. No volume.

## Next steps
Verify Concise smoke then run matched 12288 screen255 and item149. #7–9 archived and verified. If funds allow, batch-1 feasibility for 9B 32768 and 12288 and Concise 12288 on first eight seed-20261225 validation rows. No tuning. Billing lags, check elapsed time.

## Open problems
All jobs require verified private archives before shutdown. Guard .work/guard3.pid. Batch 64 research, batch 1 local, no claims across GPUs or batches. Historical runs predate the constrained decoder. Holdout untouched. Use bash .work/push after each commit.
