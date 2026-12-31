# Current state and handoff

Read this first in every session. Update it before each handoff. Last updated 2026-12-31 00:30 UTC.

## Status

- **LAPTOP SESSION, RUNNING: Experiment 10** (GPU generation; details in EXPERIMENT-LOG Experiment 10). Target questions 0-999, 8 answers each, BF16. User's limits: **$3.80 total RunPod spend** (raised from $2.00 by the user at 00:05 UTC after measured cost came out at about $3.50; start balance $4.4804) and 10 hours (until about 08:10 UTC). Two pods work from opposite ends:
  - Pod A `mraknuio6qsysz`, RTX 3090 $0.22/hr, 99.69.17.69 port 11301, ascending from 0. Laptop output results/runpod_gen/exp10-podA/.
  - Pod B `03znv2nahcypfn`, RTX 3090 Ti $0.27/hr, 64.119.209.250 port 11343, descending from 999, generating since 00:26 UTC. Output results/runpod_gen/exp10-podB/.
  - Split point: /workspace/exp10/out/bound on each pod (A feeds n < bound, B feeds n >= bound). `experiments/runpod_gen/balance.py` (nohup on the laptop, log results/runpod_gen/balance.log) moves it every 5 min by measured speed and freezes it near the end.
  - One `watch.sh` per pod (nohup on the laptop) copies parts every 2 min, grades and extracts BF16 residuals of correct answers into graded/, and terminates its pod when the pod writes DONE, total spend reaches cap - $0.03, or at the deadline. Change limits live in exp10-podX/cap and exp10-podX/deadline. Each pod also stops itself at 07:55 UTC as a backstop. `experiments/runpod_gen/project.sh` prints a projection (pod A only).
  - When both are done: check `runpodctl pod list` is empty, check all n < 1000 are present across both raw/ folders (any gap means a pod died; rent a pod and rerun gen.py with --target and --shard as needed, it skips finished questions), finish the Experiment 10 log entry, and tell the user sizes and paths for scp to the Mac.
- **HANDOFF 2026-12-30 13:50 Pacific: two sessions now.** (1) The Mac session (on the Mac mini, reached by SSH) keeps Experiment 9 running and will extract residuals later. (2) A new session on the user's laptop, which has the RunPod CLI, runs a GPU generation job for the same questions within $1.50 of credit. **If you are the laptop session, read [RUNPOD.md](RUNPOD.md) next.** The laptop cannot reach the Mac; the user moves files with scp. Decisions so far, all from the user: MATH train Levels 2-4 rotating one question at a time; 8 answers per question; no reasoning cap up to 32,768 tokens; answers capped at 2,048 after </think>; within-question short-vs-long contrast as the main analysis, pooled (paper-style) as the replication; brief temperature spikes are fine; maximize collection throughput. Experiment 9 had 9 questions saved at handoff (all with at least 2 correct answers). Code: experiments/steer_collect (Mac) and experiments/runpod_gen (GPU job input). The Mac's background-app pause helper resumes apps at 16:43 Honolulu.
- **RUNNING: Experiment 9** steering-data collection, tmux session `steer`, output [results/steer_collect/20261230T2008Z](../../results/steer_collect/20261230T2008Z/). MATH train L2-4 rotating, 8 answers per question, 8-bit weights, continuous batching, 32k limit. Stop: `touch results/steer_collect/20261230T2008Z/STOP` (finishes in-flight questions) or STOP_NOW. Log: collect.log. Next: build pooled and within-question directions, then steer on MATH-500 first 100 against the Experiment 8 BF16/8-bit baselines.
- **STOPPED (by user, 11:26 Pacific): Experiment 8** (overnight, launched 03:09 Honolulu 2026-12-30), tmux session `overnight`, output [results/overnight/20261230T1309Z](../../results/overnight/20261230T1309Z/). Parts 1-3 interleaved, then Part 4, then Part 5 until the user says stop. **Parts 1-4 done** (results in EXPERIMENT-LOG Experiment 8: 8-bit weights best, about 23% less energy per question at equal accuracy; 4-bit no better per correct answer; Part 4 skipped). Part 5 started 10:19 Pacific and was stopped by the user at 11:26 after 2 questions (1/8 correct each). Too slow (no continuous batching) and the wrong dataset: the paper builds its steering direction from GSM8K (1,000 shortest + 1,000 longest correct paths, pooled), not MATH train. Replaced by Experiment 9 (MATH train Levels 2-4, user's choice after reviewing length spread by level). Stop with `touch results/overnight/20261230T1309Z/STOP`. Monitor with experiments/overnight/watch.sh. Status in supervisor.log, worker.log, collect.log.
- **Latest: Experiment 7** finished 2026-12-30. User dropped KV quantization. At exactly 2,048 tokens, 4-bit weights with BF16 KV used 50.8% less PDTR and 48.9% less Zeus energy than BF16, coherent output, no anomalous channel. [Artifacts](../../results/energy_pilot/fixed2048-w4-20261230T1158Z/).
- **Latest: Experiment 6** finished 2026-12-30. At exactly 2,048 tokens, 4-bit weights + 4-bit KV used 48.6% less PDTR and 44.2% less Zeus energy than BF16 on two questions, but both 4-bit outputs were gibberish. Likely cause is KV quantization, untested. Suggested next: 4-bit weights with BF16 KV, same setup. [Artifacts](../../results/energy_pilot/fixed2048-20261230T1139Z/). Codex is out of credits and agy is not on PATH.
- **No evaluation is running.** The authorized [two-question BF16 vs 4-bit weight + 4-bit KV pilot](../../results/energy_pilot/20261230T1109Z/REPORT.md) finished on 2026-12-30. Both quantized outputs were repetitive and capped. The observed ~6% gross energy/token advantage is timing-sensitive. Investigate before scaling. No full launch authorized.
- Timed pause started at 01:09 Honolulu on 2026-12-30 for 59 processes, scheduled resume 09:09 Honolulu. The helper is in tmux math500 window quiet-8h. Verify live state before any experiment. See [EVALUATIONS.md](EVALUATIONS.md).
- **Draft for review** — [baseline v2](../../experiments/baseline_v2/PLAN.md) and [two-round Astra review](../../experiments/baseline_v2/REVIEW.md). Planning only. No approved v2 implementation or launch. The existing runners cannot enforce the required DRAM checks.
- The user has no wall meter and connects via SSH. See the software power observations below before revising v2.
- As of the 13:50 handoff, code and context are committed and pushed (results/, models/ and .work/ are not).
- Earlier note: nothing from this work was committed. AGENTS.md, context/, data/, experiments/, models/, results/ and the two gsm8k scripts are modified or untracked on main. .work/ is gitignored. results/ is about 1.6 GB and models/ 462 MB, so do not add them to git wholesale.

## What is known

Setup: Qwen3-0.6B, MATH-500, MLX-LM, Mac mini M4 16 GB, thinking mode, one sample per question, batch size 1, forced answer after 8,192 reasoning tokens. Details are in Experiments 3 and 4 of [the log](../EXPERIMENT-LOG.md).

All joules below are **CPU + GPU + ANE from powermetrics, gross, without DRAM**. They are neither wall power nor total system power.

| Run | Questions | Correct | J/question | Tokens/question | s/question | Capped |
| --- | --- | --- | --- | --- | --- | --- |
| BF16 | 300 | 207 (69.0%, CI 63.6 to 74.0) | 440 | 3,774 | 67.5 | 62 |
| BF16, positions 1 to 100 | 100 | 73 | 454 | 3,895 | 69.9 | 22 |
| BF16, positions 1 to 45 | 45 | 31 | 449 | 3,906 | 69.5 | 10 |
| 4-bit, positions 1 to 45 | 45 | 30 | 446 | 5,207 | 49.4 | 16 |
| 8-bit | 0 | never ran | | | | |

- BF16 accuracy describes the 300-item prefix. No full BF16 request has DRAM coverage. The isolated reading cannot establish mean DRAM energy.
- **4-bit against BF16 is inconclusive.** 4-bit used about 25% less compute energy per token but wrote about 33% more tokens, so energy per question was equal (paired difference -3 J, 95% bootstrap interval -107 to +101). Accuracy differed on 11 questions, 6 to 5. Claim no winner.
- **DRAM is not negligible.** IOReport showed about 3.0 W for BF16 (45 s) and 2.75 W for 4-bit (questions 43 and 45, 88 s each), against 0.04 W idle. That is roughly 23 to 32% of compute plus DRAM. The counter's accuracy is unverified.
- With those DRAM powers, positions 1 to 45 come to roughly 657 J (BF16) and 582 J (4-bit) per question. This is an estimate, not a measurement.
- **Most promising lead:** the 21% of BF16 questions that hit the reasoning cap used 53% of compute energy and were right 23% of the time, against 81% for the rest. They are also harder questions, so this does not show that stopping early is free.
- There is no total-energy result fit to show Jon Saad-Falcon yet.

## Proposed next steps, none authorized

1. Investigate raw SMC PDTR as the preferred internal DC estimate alongside separate component telemetry. Qualify loaded response, lag, aliasing, repeatability and block integration before scoring. No wall-power claim.
2. Proposed BF16 reference on positions 1–300 plus separate prefill, decode and short-answer workloads. Reserve 301–500 for a frozen paired study.
3. No optimization chosen. Revisit the sample size and quality margin for the chosen intervention.

Later idea: KV cache quantization. Decode reads weights plus cache per token. The BF16 cache is 114,688 bytes per context token, so beyond about 2,900 tokens it exceeds the 0.335 GB of 4-bit weights. This is why 4-bit is about 2 times faster here and not 4 times.

UPDATED-GOALS.md prioritizes long inputs with short answers. The draft addresses this separately from MATH-500.

## Software power observations · 2026-12-30

Passive inspection via SSH on Mac16,10, M4, macOS 15.3.1, no sudo, outside the app sandbox. No workload launched. AppleSMC returned float PSTR, PDTR, PD0R, VD0R and ID0R. In 417 polls over 23.96 s, PDTR and PD0R matched on every poll. PDTR changed 23 times (median interval 0.992 s) and PSTR matched the prior PDTR at all 23 transitions to five decimals. In six additional readings VD0R was about 12.66 V and VD0R × ID0R agreed with PDTR within 0.001 W. This is consistent with the power supply DC output. These are related readings, not independent calibration. No AC accuracy, loaded behavior or averaging window established. Never add components to PDTR. See [source notes](../LITERATURE.md#m4-mac-mini-software-power-boundary).

## Where things are

- BF16 code [math500_mlx](../../experiments/math500_mlx/PROTOCOL.md). Quantized copy [math500_quant](../../experiments/math500_quant/PROTOCOL.md), selected with EQWEN_BITS=4 or 8.
- Reports: [BF16](../../results/math500_mlx/20261229T232258.864596Z/report-001/summary.md) and [4-bit](../../results/math500_mlx_4bit/20261230T050908.399374Z/report-001/summary.md). Each has measurements.csv and grades.jsonl beside it, joined on unique_id. The 4-bit files include one interrupted question, position 46. Drop it.
- In experiments/math500_quant: energy.py reads the IOReport counters without root, dram.py logs them once a second, and feed.py stands in for powermetrics without a password (used for unscored tests only).
- In .work/math500: the models (qwen, qwen_4bit, qwen_8bit), launch scripts, load logs, dram_20261230T054519.csv (late 4-bit) and meter_compare.json (BF16, 44.89 s inside position 295). .work/venv is the Python environment.
- **dram.py is not started by run.py or either launch script.** Manual capture cannot satisfy the proposed v2 supervised launch.
- Known cosmetic fault: gpu_mhz in measurements.csv is a million times too small (0.00157 means about 1,570 MHz). Energy is unaffected.
- tmux session math500 is still open with idle windows.

## Working with this user

- "Please do not sabotage my research. If you don't want to do something just tell me." State limits and problems at once. The missing DRAM energy was noticed and not raised promptly, which cost trust.
- Say exactly which power is counted whenever quoting joules.
- The user is in Honolulu, 2 hours behind the Mac's Pacific clock. Give times in Honolulu time.
- The user often works from a phone and types the sudo password only in their own terminal. Ask for it once per batch of runs. Never ask for it in chat.
- Say when ready and wait for a go-ahead before a full run. Keep batch size 1.
- Do no side work on the Mac that could change the energy of a live run.
- Give short plain answers with the bottom line first.
