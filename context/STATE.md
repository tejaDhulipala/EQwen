# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 02:01 UTC

## Threshold and baseline
54% SuperGPQA. 9B off screen 32.03%, 7.946 J/q (#1), on 5.08%, 1979.883 J/q (#2) compromised by truncation and parsing. Reserve 1000 final questions, seed 20261225.

## Best result so far
None

## Running now
L40S rfpbceuuhb3rfk PID 5210 running 9B batch 64 full smoke off and on a21e380 since 01:54:52 UTC. WSL source .work/remote then remote "tail -c 350 smoke64.log". Outputs 9B-b64-smoke-*.json.
Queued PID 6184 sampleoff.log runs seeded 9B screen-off-8192 after smoke finishes using existing a21e380. Direct smoke passed 64/64 valid with positive NVML delta. Awaiting upload authorization for revised script.

## Cloud resources
Secure L40S rfpbceuuhb3rfk $1.09 per hour since 01:10:35 UTC. $1.101/h including storage. Estimated $0.92 spent, $14.08 left. Starting account balance $18.85747. Local tmux eqwen_limit stops at 14:25 UTC.

## Next steps
1. Check smoke64.log. Next smoke seeded 9B off and on at 32768, brief explicit reasoning and native vLLM thinking budget. Greedy is diagnostic only. Research batch 64, local batch 1.
2. Measure both 4B baselines. Prioritize reducing generated tokens on individual questions. Verify transfer to batch 1.
3. Confirm frozen candidate and baselines on untouched final set before 17:00 UTC.

## Open problems
Greedy thinking truncated 169/256. Parser fixed in c2249ae. bench.py now uses sampled decoding and a full-batch smoke prerequisite. WSL .work/remote defines remote, put and get. Both models and env are in /workspace. Only screen.jsonl uploaded. Local .work/data holds splits. Use bash .work/push after each commit. Issue 1 resolved.
