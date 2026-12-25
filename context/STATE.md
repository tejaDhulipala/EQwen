# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 11:41 UTC

## Threshold and baseline
54% is adjustable, no replacement chosen. Seed 20261225, fixed 256 screen. Working comparison excludes question 149 post hoc. #6 thinking 122/255 (47.84%), full 123/256 (48.05%) at 5905.412 J/question. No separate subset NVML. #5 off 78/255 (30.59%) at estimated 7.56 J/question, full 79/256 (30.86%) at 18.148 J/question. Both fa0c07e, L40S e85dc6a1, batch 64, 32768 output cap.

## Best result so far
No verified APJ improvement. Thinking lost 25 responses to the cap and another 24 to parsing. No tuned decision on the holdout.

## Running now
Experiment 7 launched 11:40 UTC. 9B b64 screen255-on-32768, item149-on-32768, then smoke-off-1 in plain3.log. GPU 2fe3b69a, revision 0a4113301ad4e68a8ab867b19b487386bd4de4db. Smoke-on-32768 passed 64/64 valid, 59 natural, 5 cap, 0 early, 2243.46 s, 230.35 W, 128 records verified via collect_responses.py.

## Cloud resources
Secure L40S zndqo80dgyix6o started 10:55:48 UTC, expected USD 1.101/h. Prior billing USD 4.24766. Local emergency guard 19:25:48 UTC, stop sooner after verified response collection. No volume.

## Next steps
Verify via bash .work/verify3 9B-single-b64-{screen255-on-32768,item149-on-32768,smoke-off-1}, log #7, commit and push. After direct smoke passes measure matched off-1. Prespecified 12288 on parent and Concise (see literature). No deadline, user unavailable until 05:00 Hawaii.

## Open problems
All jobs require verified private archives before shutdown. Guard .work/guard3.pid. Batch 64 research, batch 1 local, no claims across GPUs or batches. Historical runs predate the constrained decoder. Holdout untouched. Use bash .work/push after each commit.
