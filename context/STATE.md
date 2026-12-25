# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 20:08 UTC

## Threshold and baseline
Provisional 54%. #9 plain 9B 12288 now qualifies at 140/255 (54.90%), 3446.09 J/question, APJ 0.00015932. Full including separately metered 149, 141/256 (55.08%), 3692.24 J/question. Fixed exclusion post hoc. Seed 20261225, L40S 2fe3b69a b64.

## Best result so far
#15 exploratory margin escalation, 144/255 (56.47%), 2702.41 J/question, .00020896 APJ. Full including isolated 149, 145/256 (56.64%), 2951.55 J/question. 1.312x #9 APJ. Fixed-outcome replay 139/255 vs 140/255 plain. Accuracy gain from regeneration. Primary 128 routing under threshold. No local routing or holdout claim.

## Running now
None

## Cloud resources
Secure Cloud L40S zndqo80dgyix6o started 10:55:48 UTC, stopped at 20:07:48, confirmed EXITED at 20:08. Earlier pod rfpbceuuhb3rfk stopped. 32 archives, 5092 records verified locally before stop. USD 4.24766 earlier plus estimated USD 10.14 this pod including storage. Total approx USD 14.39 of 15. Billing lags. No further launches.

## Next steps
No GPU launches under residual funds. Report in ROUTING-RESULT.md. With future budget confirm routing on untouched data and repeated seeds. Calibrate an online margin cutoff on the prescribed external mixture only. Keep first eight validation rows from #11 out of independent confirmation. Concise and routing batch 1 untested.

## Open problems
Human priority is a substantive, controlled method result. #13–15 document it. Measured controls only at 128, replay at 64/128/192. #11 batch-1 plain check only eight questions. Final 1000 untouched. Use bash .work/push and verify remote tip. If SSH fails, bash .work/push_https and bash .work/confirm3.
