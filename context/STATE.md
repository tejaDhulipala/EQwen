# Purpose
A snapshot of where the project is right now, so an agent with no memory can continue. Overwrite it; don't append. History belongs in EXPERIMENT-LOG.md. Keep it under one page.

# Format
Keep the headings below. Write "None" under an empty one.

# Current State
Last updated: 2026-12-25 01:24 UTC

## Threshold and baseline
54% SuperGPQA. 9B off screen 32.03%, 7.946 J/q (#1), on pending. Reserve 1000 final questions, seed 20261225.

## Best result so far
None

## Running now
L40S rfpbceuuhb3rfk launch.sh PID 921 running d8e28f4 plain screen on 8192 from 01:17 UTC . WSL source .work/remote then remote "tail setup.log plain.log". Outputs in /workspace/9B-screen-*.json{,l}.

## Cloud resources
Secure L40S rfpbceuuhb3rfk $1.09 per hour since 01:10:35 UTC. $1.101/h including storage. Estimated $0.25 spent, $14.75 left. Local tmux eqwen_limit stops at 14:25 UTC.

## Next steps
1. Verify reasoning length, truncation and parser behavior.
2. Screen plain 9B both modes before testing budget or confidence policies.
3. Confirm frozen candidate and baselines on untouched final set before 17:00 UTC.

## Open problems
None
