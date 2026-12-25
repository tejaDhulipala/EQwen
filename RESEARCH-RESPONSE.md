# Can a local assistant double accuracy per joule by thinking selectively?

**My recommendation is to keep SuperGPQA as a difficult reasoning test, add one assistant task, and test a simple confidence rule before training a router.** For the fastest assistant experiment, I would start with When2Call. For stronger evidence that the assistant can actually produce a usable tool call, I would use BFCL. Neither alone establishes that a general-purpose assistant is twice as efficient.

## Does SuperGPQA have enough variety?

Yes for a first experiment. Whether a router can exploit that variety remains open. The most important question is whether we can predict **when extra reasoning will change a wrong answer to a right one, at an acceptable energy cost**. Some hard questions defeat both modes. Some easy ones get worse with more reasoning.

I joined our fixed development questions to the [published difficulty and discipline labels](https://huggingface.co/datasets/m-a-p/SuperGPQA). Our working comparison omits question 149 because of a previously observed direct-answer outlier. The last row shows the full sample. The separate 1,000-question holdout was untouched. [Project audit](context/FINDINGS.md)

| Development questions | Easy | Middle | Hard | Total |
|---|---:|---:|---:|---:|
| Science and engineering | 36 | 64 | 75 | 175 |
| Other disciplines | 32 | 44 | 4 | 80 |
| Working comparison | 68 | 108 | 79 | 255 |
| Full screen | 68 | 108 | 80 | 256 |

**75 of the 79 hard questions are science or engineering.** A router could look good by recognizing subject matter. The full benchmark has a similar imbalance. The authors also found that the easy-to-hard accuracy gap varied from about 7 percentage points for DeepSeek-R1 to 25 for Qwen2.5-14B-Instruct. [SuperGPQA paper, overview and Table 4](https://arxiv.org/pdf/2502.14739)

To test for shortcuts, compare the router with random escalation *within each subject*, keeping the same escalation rate per subject. Then compare energy at matched accuracy. If the router adds little within subjects, it may mostly be recognizing subjects. Also evaluate a frozen rule on an entirely different task family. [WILDS on distribution shifts](https://arxiv.org/abs/2012.07421)

### What our 9B runs actually show

In [experiments 5 and 6](context/EXPERIMENT-LOG.md), both modes were right on 51 of 255 questions, thinking alone on 71, direct alone on 27, and neither on 106. With hindsight we could have answered 149/255 correctly (58.43%) by invoking thinking only on the 71 questions it uniquely solved. That is a diagnostic upper bound on those saved outcomes. It gives no estimate of achievable energy savings.

The direct and thinking runs scored 30.59% and 47.84% on the 255 items. We cannot isolate their measured subset energy. On all 256, direct scored 30.86% at 18.15 J/question and thinking scored 48.05% at 5,905.41 J/question. Thinking lost 25 answers to truncation and 24 to parsing. The corrected decoder needs a fresh baseline. [LLMRouterBench](https://arxiv.org/abs/2601.07206) also found a substantial gap between hindsight selection and learned routers.

## Which benchmark is closest to the actual goal?

| Workload | What it measures cheaply | Main limitation |
|---|---|---|
| [When2Call](https://huggingface.co/datasets/nvidia/When2Call/blob/main/README.md) | 3,652 MCQs about calling a tool, asking for clarification, or admitting the available tools cannot help. No paid judge needed. | All questions require external information, so a direct factual response is always wrong. The official evaluation scores whole candidate responses by likelihood. Our one-letter variant would be an adaptation. [Method](https://arxiv.org/pdf/2504.18851) |
| [BFCL Live](https://gorilla.cs.berkeley.edu/blogs/12_bfcl_v2_live.html) | Single-turn function and argument selection using programmatic syntax checks. | It shares source material with When2Call. Treat them as related tests. |
| [IFBench](https://github.com/allenai/IFBench) | Held-out WildChat requests with 58 types of automatically checked constraints. | Following a format does not guarantee a useful or factually correct answer. |
| [MMLU-Pro](https://huggingface.co/datasets/TIGER-Lab/MMLU-Pro) | A broader academic MCQ comparison with up to ten options. | Includes original MMLU items. Check overlap before using MMLU for development. |
| [MBPP](https://github.com/google-research/google-research/tree/master/mbpp) | Short Python tasks graded by tests. | Isolated functions do not measure repository-level or agentic coding. |
| [AppWorld](https://arxiv.org/abs/2407.18901) | Everyday multi-app tasks graded by resulting application state. | Requires interactive execution. Save it for a later end-to-end evaluation. |

[WildChat](https://arxiv.org/abs/2405.01470) is useful for estimating what requests people make. It does not provide a universal exact answer key. [Terminal-Bench](https://www.tbench.ai/news/leaderboard-integrity-and-timeouts) adds container and timeout costs. I would defer both as primary quality evaluations.

[Alibaba reports](https://huggingface.co/Qwen/Qwen3.5-9B) 9B versus 4B scores of 58.2 versus 52.9 on SuperGPQA, 82.5 versus 79.1 on MMLU-Pro, and 66.1 versus 50.3 on full BFCL-V4. These aggregate gaps say little about whether a router can identify individual questions worth escalating. The BFCL-V4 gap also may not apply to the single-turn portion.

## Where do router labels come from?

**You need prompts and a way to check success. You can generate the routing labels yourself.** Some useful sources are below. Review provenance and remove overlaps with any evaluation data before using them.

| Source | Available development material |
|---|---|
| [NVIDIA Nemotron knowledge MCQA](https://huggingface.co/datasets/nvidia/Nemotron-RL-knowledge-mcqa/blob/main/README.md) | 617,020 synthetic training and 68,553 validation rows covering multiple domains. |
| [AI2 ARC](https://huggingface.co/datasets/allenai/ai2_arc/blob/main/README.md) | 2,251 Easy and 1,119 Challenge training questions, plus separate validation and test splits. Check for saturation on modern models. |
| [When2Call](https://huggingface.co/datasets/nvidia/When2Call/blob/main/README.md) | 15,000 supervised and 9,000 preference rows. The training source is APIGen and the evaluation source is BFCL Live. These training formats require adaptation for a letter-based router. |
| [AI2 instruction-following data](https://huggingface.co/datasets/allenai/IF_multi_constraints_upto5) | Prompts with up to five verifiable constraints, useful for developing a policy before IFBench. |
| [Salesforce xLAM](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k) | 60,000 function-calling examples from APIGen. Check source overlap with When2Call training. |

Start with two modes of the same 9B model. For each external development question, score both answers. Assign +1 if thinking fixes an error, -1 if it spoils a correct direct answer, and 0 if correctness is unchanged. Estimate expected improvement relative to extra energy. Repeat a subset across seeds to check stability. A single lucky generation is a noisy label. Batch-wide NVML readings cannot supply exact per-item energy labels, so validate the complete policy with measured runs.

Using an official training split for learning and an independent test split for reporting is standard. A custom split supports a narrower claim about that distribution. For this project, keep **all** SuperGPQA questions out of training, calibrate elsewhere, group related templates together, and freeze the policy before final evaluation. [RouteLLM](https://arxiv.org/pdf/2406.18665) used preference data and supplementary validation supervision and checked for contamination. [Humanity's Last Exam](https://arxiv.org/pdf/2501.14249) and [FrontierMath](https://epoch.ai/latest/openai-and-frontiermath) illustrate why an evaluation benchmark need not provide a corresponding training corpus.

## The smallest useful experiment

1. Smoke-test direct and thinking modes with the corrected answer rule. Measure both on a fixed, externally sourced development sample. Record accuracy, answer confidence, cap hits, time, and board energy.
2. Try a simple rule. Accept the direct answer when the probability gap between the best and second-best valid options is large. Otherwise invoke thinking. Choose the threshold on external validation data. [Language Model Cascades](https://arxiv.org/abs/2404.10136) motivates this baseline and explains why confidence can fail.
3. Compare with always-direct, always-thinking, fixed shorter thinking budgets, and random escalation at comparable measured energy. Count the first answer and every retry. If a fixed budget wins, use it. If the confidence rule beats random within subjects, investigate a trained router.
4. Freeze the method and test transfer to SuperGPQA and one assistant workload. Report each separately. Do not set a workload mix to maximize the aggregate score.
5. Use batch 64 for development. Verify the winner against matched batch-1 baselines on the same questions and accelerator. [TokenPowerBench](https://arxiv.org/abs/2512.03024) discusses how inference settings affect energy.

A reasonable **proposed** success criterion is at least 2x accuracy per joule with at most two absolute percentage points of accuracy loss. At a hypothetical 58.2% baseline and 56.2% candidate, the candidate can spend at most 56.2 / (2 × 58.2) = 48.3% of baseline energy. This is a target, not a result or an agreed threshold.

If the confidence rule fails, I would investigate adaptive stopping before training a large router. A [study of Qwen3.5-9B](https://arxiv.org/abs/2611.02278) found substantial reasoning after answers stabilized, but simple early agreement rules also lost accuracy. [HRBench](https://arxiv.org/pdf/2605.28398#page=6) found that the value of thinking varied with task domain. Neither establishes local energy savings for our system.
