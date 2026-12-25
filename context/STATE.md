# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 14:30 UTC

## Threshold and baseline
54% provisional, unchanged. Seed 20261225. #7 plain thinking 152/255 (59.61%) at 8845.42 J/question, APJ 0.00006739. Fixed exclusion 149 post hoc. Including isolated 149, 153/256 (59.77%), 9071.50 J/question. 32768 reasoning, 40 caps, 0 invalid, 0 early. Batch 64, L40S 2fe3b69a.

## Best result so far
#7 qualifies, #8 matched direct 83/255 (32.55%), 7.811 J/question, APJ 0.041671. Full including isolated 149, 83/256 (32.42%), 7.869 J/question. No local or holdout claim.

## Running now
9B b64 smoke-on-12288, direct3.log, GPU 2fe3b69a on zndqo80dgyix6o. Watcher .work/track3 verifying. Concise ready in /workspace/Concise. CPU packaging verified in prepare2.log (427 tensors, payload dfdffb8e, 248077 matching token IDs). No Concise generation yet.

## Cloud resources
Secure L40S zndqo80dgyix6o started 10:55:48 UTC, expected USD 1.101/h. Prior billing USD 4.24766. Local emergency guard 19:25:48 UTC, stop sooner after verified response collection. No volume.

## Next steps
Verify 12288 smoke then measure matching screen255 and isolated item149 on 9B, then smoke and evaluate Concise at same limit. No training or tuning on SuperGPQA. #7 and #8 verified private archives. No deadline, user unavailable until 05:00 Hawaii.

## Open problems
All jobs require verified private archives before shutdown. Guard .work/guard3.pid. Batch 64 research, batch 1 local, no claims across GPUs or batches. Historical runs predate the constrained decoder. Holdout untouched. Use bash .work/push after each commit.
