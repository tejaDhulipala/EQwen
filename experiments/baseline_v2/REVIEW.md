# Baseline v2 design review · 2026-12-30

Two rounds with a second Astra researcher after the user switched reviewers. This is a summary of the exchange. No models were evaluated.

## Round 1 · energy and study design

I proposed a fresh BF16 run of all 500, with a possible reserve of the last 200, future alternating paired blocks, AC plus internal channels, and separate profiling. I asked what would invalidate either energy or accuracy claims.

The reviewer recommended reserving the 200 until a method is fixed. Previous results had already informed hypotheses on the first 300. They also called for identical serving windows across instruments, including work between requests, raw channel identities, a deliberately broken DRAM rehearsal and explicit treatment of the four-channel sum as a modeled index. They challenged the ability of the old math prompts to measure prefill.

I adopted those changes. The archived samples showed that 205 of 300 prefills had fewer than five meter intervals. The 45 matched questions also indicated wide uncertainty, so the previous 100-item quantization plan is unsuitable for ruling out small accuracy losses.

## Round 2 · challenge the revised design

I proposed 30 descriptive blocks of ten, then 20 fresh paired blocks on reserved items, a separate long-input workload, repeatability checks and sensitivity to edge timing. I asked how block order, drift, small effects and repeated use of the holdout could undermine the result.

The reviewer suggested balancing order within sessions, repeating warmup on either arm, reporting effects by order, randomization and leave-one-pair-out analyses, and adding KV capacity, process CPU time, page traffic and logger backlog. They estimated about 28% detectable efficiency improvement at 200 independent pairs under the old variance. They also recommended a trivial baseline on separate examples before locking a short-answer workload.

I incorporated these into the [plan](PLAN.md). I chose a fixed 500-item HotpotQA subset with a separate training pilot to bound the extra work. I left the acceptable accuracy loss open because it depends on the use case. Neither review establishes sensor accuracy or guarantees statistical power.
