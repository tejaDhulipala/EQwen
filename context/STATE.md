# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 14:22 UTC

## Threshold and baseline
54% provisional, unchanged. Seed 20261225. #7 plain thinking 152/255 (59.61%) at 8845.42 J/question, APJ 0.00006739. Fixed exclusion 149 post hoc. Including isolated 149, 153/256 (59.77%), 9071.50 J/question. 32768 reasoning, 40 caps, 0 invalid, 0 early. Batch 64, L40S 2fe3b69a.

## Best result so far
Seeded thinking exceeds provisional threshold. No verified APJ improvement. No local usage or holdout result.

## Running now
Launched 9B b64 screen255-off-1 item149-off-1 smoke-on-12288 at 14:21:48 UTC on zndqo80dgyix6o GPU 2fe3b69a, direct3.log. Benchmark unchanged from 0a41133. Check via bash .work/show3 direct3 and .work/verify3.

## Cloud resources
Secure L40S zndqo80dgyix6o started 10:55:48 UTC, expected USD 1.101/h. Prior billing USD 4.24766. Local emergency guard 19:25:48 UTC, stop sooner after verified response collection. No volume.

## Next steps
Verify direct #8 (smoke-off-1 passed, all 64 valid) and 12288 smoke separately. Prespecified 12288 on parent and Concise (see literature). Smoke every setting before scaling. No deadline, user unavailable until 05:00 Hawaii. #7 logged, verified 512 private experiment records plus smoke.

## Open problems
All jobs require verified private archives before shutdown. Guard .work/guard3.pid. Batch 64 research, batch 1 local, no claims across GPUs or batches. Historical runs predate the constrained decoder. Holdout untouched. Use bash .work/push after each commit.
