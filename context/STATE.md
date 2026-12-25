# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 01:51 UTC

## Threshold and baseline
54% SuperGPQA. 9B off screen 32.03%, 7.946 J/q (#1), on 5.08%, 1979.883 J/q (#2) compromised by truncation and parsing. Reserve 1000 final questions, seed 20261225.

## Best result so far
None

## Running now
L40S rfpbceuuhb3rfk PID 4428 running 9B batch 16 full smoke off and on a21e380 since 01:48:57 UTC. WSL source .work/remote then remote "tail smoke16.log". Outputs 9B-b16-smoke-*.json.
Queued a21e380 batch 64 off and on full smoke after 4428 at 01:51 UTC, smoke64.log. Exclude batch 16 diagnostic from comparisons.

## Cloud resources
Secure L40S rfpbceuuhb3rfk $1.09 per hour since 01:10:35 UTC. $1.101/h including storage. Estimated $0.72 spent, $14.28 left. Local tmux eqwen_limit stops at 14:25 UTC.

## Next steps
1. Human chose batch 64 for testing and tuning and batch 1 for local tests. Check each smoke before scaling.
2. Check 9B decoding loops and measure 4B both ways.
3. Confirm frozen candidate and baselines on untouched final set before 17:00 UTC.

## Open problems
169/256 truncated on greedy thinking and parser missed standalone letters after prose.
