# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 04:18 UTC

## Threshold and baseline
54% provisional, prioritize measured 9B thinking regardless of accuracy. 9B off screen 32.03%, 7.946 J/q (#1), on 5.08%, 1979.883 J/q (#2) compromised by truncation and parsing. Reserve 1000 final questions, seed 20261225.

## Best result so far
None

## Running now
9B batch 64 seeded smoke a21e380 finished. 35/64 truncated and invalid at 8192, do not scale this thinking cap. L40S rfpbceuuhb3rfk.
Matched 32K direct #5 includes post hoc sensitivity for question 149. Full run, 30.86% at 18.148 J per question. User approved transfer to this verified pod.
4B a21e380 smoke at 14336 complete. Direct passed, thinking 22 truncated and 24 invalid of 64. Extend to 32768 before scaling.
9B at 14336 completed with 20 truncated, 21 invalid. Direct passed.
PID 16444 running plain 9B batch 64 screen-on-32768 in /workspace/baseline since 03:38 UTC. Code fa0c07e. Monitor baseline/screen.log. Full smoke 35 of 64 correct, 7833.68 J per question, 9 truncated, 10 invalid.
This in-flight baseline predates the permanent one-token answer instruction. Finish as launched. All new SuperGPQA runs must constrain the final letter, including new matched baselines. New bench.py uses off-1 or on-N and screen255 for paired working set. Unit-tested only, requires fresh GPU smokes. Remote baseline directory remains fa0c07e.
Use 255 excluding screen question 149 as working reference. For #6 report both subset and full accuracy. No per-item NVML, avoid claiming measured subset energy.
Cancelled both waiting jobs 9686 and 11700 before launch. No further work queued.

## Cloud resources
Secure L40S rfpbceuuhb3rfk $1.09 per hour since 01:10:35 UTC. $1.101/h including storage. Estimated $3.40 spent, $11.60 left. Starting account balance $18.85747. Local tmux eqwen_limit stops at 14:25 UTC.

## Next steps
1. Collect aggregate summary from baseline, verify counts, stop pod promptly. Commit #6 with log and state, push and verify.
2. Stop pod when done. No new threshold chosen. Keep final 1000 untouched.

## Open problems
Use source .work/slower then remote or get. Only screen.jsonl uploaded. Commit and bash .work/push after logging. Obtain matched off at same cap for fair comparison if needed. Research before implementation or experiment.
