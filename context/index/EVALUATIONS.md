# Evaluation handoff

Read [CURRENT-STATE.md](CURRENT-STATE.md) first. All launches are on hold until the user asks for one.

## Keep background apps paused during experiments

The user requested this on 2026-12-30, including the other local account. Cover the entire measurement period from idle through final telemetry. Before launch review the [timed pause helper](../../experiments/energy_pilot/quiet.py), confirm its selected apps and check running processes, READY and the resume deadline. The helper takes a snapshot and resumes its selected processes after 8 hours or on Ctrl-C. It does not catch new processes or extend itself. Never assume a previous pause is still active. Check for new load at every block. Keep SSH, tmux, networking, monitoring and essential OS/security services running. Let heavy maintenance finish before measuring.

Use the user's private terminal for sudo. For a long run plan sufficient quiet time and renew between blocks before the timer expires. If the pause cannot cover the next block and trailing measurement, hold dispatch until coverage is restored. Do not stack helpers over already stopped apps. Resume the original set at the agreed end or after the experiment if extended. Record disruptions and affected windows.

- The user approved the [MATH-500 protocol](../../experiments/math500_mlx/PROTOCOL.md) and authorized launch once powermetrics passes preflight. The [problem order](../../experiments/math500_mlx/order.csv) is fixed. Check the latest user instructions and [experiment log](../EXPERIMENT-LOG.md) for subsequent launch or stop decisions.
- For this baseline the user chose Qwen3-0.6B BF16 on MLX-LM. Force an answer after 8,192 reasoning tokens and log every intervention. Pause before scored inference if energy cannot be measured. The user decides when to stop based on elapsed time and count. A partial prefix is acceptable.
- Preserve each original question, model reasoning text and final response, including forced, failed and interrupted trials. Keep gold answers and solutions out of the prompt.

## Proposed v2

Read the [full draft](../../experiments/baseline_v2/PLAN.md) before planning another run. No v2 launch is authorized. The commands below are historical v1 instructions. They lack supervised DRAM collection, joint preflight and continuous enforcement. The launch gate in [AGENTS.md](../../AGENTS.md) applies even if the v1 preflight passes.

## Historical MATH-500 v1 launch and monitoring

Run from the EQwen root on the Mac mini. The pinned environment and inputs live in .work/venv and .work/math500. The helper runs from a local user Terminal where sudo can prompt privately. Its only privileged executable for data collection is Apple powermetrics.

```zsh
experiments/math500_mlx/meter.command
```

After all five probe samples have arrived, start the unprivileged runner separately with Metal access. The helper waits for the FIFO and serves **one session per launch**. Keep the Terminal open through the final idle window. When it prints "Session over", press Ctrl-C and rerun it before the next session, including after a failed preflight.

Preflight drives about 30 s of known GPU pulses and pauses unless the power readings line up with them. meter_check.py runs the same test alone. **The user asked to be told before the full run starts. Wait for their go-ahead.**

```zsh
env HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false MPLCONFIGDIR="$PWD/.work/math500/mpl" caffeinate -i .work/venv/bin/python -u experiments/math500_mlx/run.py
```

- Start both the helper and the runner inside tmux on the Mac, so that a dropped app connection cannot end the run. Any edit to a file in the runner's SOURCE list changes its hash and rules out --resume, so do not edit those files during a run. After a fault with no code change, restart the helper and use --resume.
- Read status.json in the printed run directory. Report elapsed scored time and completed count approximately every minute. Keep correctness out of progress updates.
- For an ordinary user stop, touch STOP inside the **current session** directory under sessions/. For an immediate user stop, touch STOP_NOW there. Wait for final idle, session.json and the offline report.
- An infrastructure pause before any scored question and before the manifest is sealed requires a fresh launch after resolving the fault. Preserve the old directory. For a sealed run use --resume followed by the run directory. Verify the journal, prefix, metadata and energy first. A fault during a completed question with missing energy needs explicit resolution.
- Update the experiment log on launch, pause, resume and final stop. Compare the exact completed IDs in future arms.
- If the Mac runs short of disk space, the user allows logs to go to their Google Drive under Technical Projects / Projects / equen (name as dictated, so confirm the match). Upload only when space is short.
- powermetrics excludes DRAM. Record it with experiments/math500_quant/dram.py in every energy run and report energy with and without it. Neither run.py nor the launch scripts start it.
- For 4-bit or 8-bit, use experiments/math500_quant with EQWEN_BITS=4 or 8 set for the runner. Its meter.command takes the number of runs and asks for the password once. .work/math500/launch_quant.sh starts 4-bit and then 8-bit at once when a helper is ready, so do not run it without a go-ahead.
