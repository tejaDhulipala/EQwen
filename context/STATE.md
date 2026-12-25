# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 01:42 UTC

## Threshold and baseline
54% SuperGPQA. 9B off screen 32.03%, 7.946 J/q (#1), on 5.08%, 1979.883 J/q (#2) compromised by truncation and parsing. Reserve 1000 final questions, seed 20261225.

## Best result so far
None

## Running now
L40S rfpbceuuhb3rfk running timing.py PID 3179 from 01:42 UTC. WSL source .work/remote then remote "tail timing.log". Outputs in /workspace/timing.jsonl.

## Cloud resources
Secure L40S rfpbceuuhb3rfk $1.09 per hour since 01:10:35 UTC. $1.101/h including storage. Estimated $0.59 spent, $14.41 left. Local tmux eqwen_limit stops at 14:25 UTC.

## Next steps
1. Review timing and get human batch decision, then rerun baselines with corrected parsing and sampling.
2. Check 9B decoding loops and measure 4B both ways.
3. Confirm frozen candidate and baselines on untouched final set before 17:00 UTC.

## Open problems
169/256 truncated on greedy thinking and parser missed standalone letters after prose.
