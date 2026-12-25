# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 02:39 UTC

## Threshold and baseline
54% SuperGPQA. 9B off screen 32.03%, 7.946 J/q (#1), on 5.08%, 1979.883 J/q (#2) compromised by truncation and parsing. Reserve 1000 final questions, seed 20261225.

## Best result so far
None

## Running now
9B batch 64 seeded smoke a21e380 finished. 35/64 truncated and invalid at 8192, do not scale this thinking cap. L40S rfpbceuuhb3rfk.
Seeded 9B direct screen #4 30.86%, 27.706 J per question. User approved EQwen code and splits to this verified pod. 384cd1e staged as budget_eval.py, SHA checked.
4B a21e380 smoke at 14336 complete. Direct passed, thinking 22 truncated and 24 invalid of 64. Extend to 32768 before scaling.
9B at 14336 completed with 20 truncated, 21 invalid. Direct passed.
Running PID 8604 long.log after 7799 using budget_queue.sh and budget_launch.sh (launch wrappers pointing to budget_eval.py). 9B 64 smoke off 32768, brief 1536, budget 1024, on 32768. Use source .work/slower for intermittent SSH timeouts.
Queued PID 9686 smalllong.log after 8604 for 4B batch 64 off and on smoke at 32768 using 384cd1e.
Queued PID 11700 cue.log after 9686 for 9B batch 64 smoke-cue-2048 smoke-cue-6144 on 92debdd staged as cue_eval.py using cue_launch.sh and cue_queue.sh.
Native budget 1024 closed all thinking blocks but 51 responses exhausted the answer allowance. Next test cue mode with separate metered prefill and one sampled A-J token. Inspect at_budget separately from final truncation.

## Cloud resources
Secure L40S rfpbceuuhb3rfk $1.09 per hour since 01:10:35 UTC. $1.101/h including storage. Estimated $1.63 spent, $13.37 left. Starting account balance $18.85747. Local tmux eqwen_limit stops at 14:25 UTC.

## Next steps
1. Research before implementation or experiment per AGENTS.md. Inspect all smoke summaries. Pick a matched cap with low truncation for both models and scale seeded baselines. Greedy is diagnostic only. Research batch 64, local batch 1.
2. Measure both 4B baselines. Prioritize reducing generated tokens on individual questions. Verify transfer to batch 1.
3. Confirm frozen candidate and baselines on untouched final set before 17:00 UTC.

## Open problems
Greedy thinking truncated 169/256. Parser fixed in c2249ae. bench.py now uses sampled decoding and a full-batch smoke prerequisite. WSL .work/remote defines remote, put and get. Both models and env are in /workspace. Only screen.jsonl uploaded. Local .work/data holds splits. Use bash .work/push after each commit. Issue 1 resolved.
1. Inspect 9B-b64-smoke-on-32768.json and direct smoke. Run plain seeded 9B 64 screen-on-32768 using budget_launch.sh (384cd1e). Report all 256 including capped and invalid responses. Research logged in LITERATURE.md. No threshold gate.
2. Stop pod when done. No new threshold chosen. Keep final 1000 untouched.

## Open problems
Use source .work/slower then remote or get. Only screen.jsonl uploaded. Commit and bash .work/push after logging. Obtain matched off at same cap for fair comparison if needed. Research before implementation or experiment.
