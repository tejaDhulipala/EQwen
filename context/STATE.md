# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 17:37 UTC

## Threshold and baseline
Provisional 54%. #9 plain 9B 12288 now qualifies at 140/255 (54.90%), 3446.09 J/question, APJ 0.00015932. Full including separately metered 149, 141/256 (55.08%), 3692.24 J/question. Fixed exclusion post hoc. Seed 20261225, L40S 2fe3b69a b64.

## Best result so far
#10 Concise 12288, 138/255 (54.12%), 3021.94 J/question, APJ 0.00017908. Full including isolated 149, 139/256 (54.30%), 3137.42 J/question. Relative to #9, 1.124x APJ with 0.78-point loss. #7 plain 32768 59.61%, 8845.42 J/question. #8 direct below threshold. No local or holdout claim.

## Running now
Batch-1 local8 9B 32768 then 12288 since 16:58 UTC on zndqo80dgyix6o, plainLocal3.log. Router smoke queued automatically after local8 12288 summary + 8 seconds, route-smoke.log. No benchmark scores without manual smoke verification. Routing code cd50436, local code 5f556f9.

## Cloud resources
Secure L40S zndqo80dgyix6o started 10:55:48 UTC, USD 1.09/h plus storage, estimated USD 1.102/h all in. Prior bill USD 4.24766. Budget guard .work/guard4.pid at 20:10:48 UTC (9.25 h, estimated total USD 14.44). Stop sooner after verified response collection. No volume.

## Next steps
Human priority routing result before budget exhausts. Prespecified margin vs GPT-4 augmented RouteLLM BERT and random at 128/255 escalations to 9B 12288, plus 64/128/192 replay. See LITERATURE.md. Fetching router weights. Prioritize physical quota runs, then Concise batch 1 if budget permits. Never exceed USD 15.

## Open problems
All jobs require verified private archives before shutdown. Batch 64 research, batch 1 local, no claims across GPUs or batches. Historical runs predate the constrained decoder. Holdout untouched. Use bash .work/push after each commit.
