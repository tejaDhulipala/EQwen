# Purpose
The purpose of this file is to describe findings noticed, general trends throughout experiments, and conjectures with mounting evidence. You may delete findings if the counterevidence outweighs the evidence after further experimentation. 

# Format
Use the following format for each finding.
## Title (No more than 15-word description of finding)
### Evidence
Evidence that supports this finding. Can reference experiment numbers in EXPERIMENT-LOG.md.
### Counterevidence
Evidence that does not support this finding. Can be empty. Can reference experiment numbers in EXPERIMENT-LOG.md.

# Example Finding   
## Not Using CV Leads to Large Discrepency Between Val and Test
### Evidence
The model configs from experiments 3, 6, 9 were tested on the Kaggle private dataset and received F2 scores 0.1 less than their validation score. However, online blog posts showed a much smaller gap when using CV. 
### Counterevidence
None.

# Findings

## Smaller batches disproportionately slow reasoning on the L40S
### Evidence
Experiment 3 held generated token counts fixed. Batch 1 took 28.27 times as long as 64 for short reasoning prefixes and 4.11 times as long for direct answers. Energy per question increased monotonically as batch size fell in both workloads.
### Counterevidence
Only one run per setting. Full-length sampled reasoning, different cards and other inference runtimes remain untested.

## Seeded thinking can exhaust 8192 tokens without obvious verbatim loops
### Evidence
On the first 64 screen questions, all 35 sampled 9B length stops lacked a closing thinking tag. In the last 600 whitespace-delimited words, at most 3.21% of sliding eight-word windows repeated a previous window in that suffix. In experiment 2 on the same 64 questions, 9 of 41 greedy length stops exceeded 25% repeats.
### Counterevidence
Exploratory smoke diagnostic only. This misses paraphrases and does not measure reasoning quality. Sampling and penalties changed together.

## A direct answer can precede hundreds of extra tokens
### Evidence
In experiments 4 and 5, question 149 began with the correct letter and continued into an explanation. The other 255 replies used two tokens each. All A-J letters are single tokens for the 9B tokenizer. Re-tokenizing experiment 5 responses found agreement between the first token and scored choice on 256/256.
### Counterevidence
One screen and one seed. Changing the decoder can affect generation. No one-token energy savings have been measured.

## Longer reasoning improves screen accuracy but still loses answers to formatting
### Evidence
Experiments 5 and 6 used one seeded vLLM session. Thinking recovered 71 answers missed by direct sampling and lost 27. Of 256 questions, 25 ran out of tokens and 24 additional normally completed replies failed parsing.
### Counterevidence
One development screen. The result cannot establish performance under constrained final answers or on the holdout.

## Earlier rejected replies contained extractable choices
### Evidence
An offline audit of the 53 normally stopped responses rejected in experiment 2 found more than one character after trimming the final answer in all 53. The later parser extracted a choice for all 53 without consulting the answer key. This checks extraction only and does not replace the logged score.
### Counterevidence
Experiment 6 already used the revised parser. Its 24 rejected normal replies are unavailable, so the earlier recovery rate cannot be applied to them.

## Subject and difficulty are strongly associated on the development screen
### Evidence
Using the frozen seed 20261225, join screen UUIDs to the original [SuperGPQA metadata](https://huggingface.co/datasets/m-a-p/SuperGPQA). Exclude the previously specified one-based item 149 for the working comparison. No holdout analysis.

| Development items | Easy | Middle | Hard | Total |
|---|---:|---:|---:|---:|
| Science and engineering | 36 | 64 | 75 | 175 |
| Other disciplines | 32 | 44 | 4 | 80 |
| Working screen | 68 | 108 | 79 | 255 |
| Original screen | 68 | 108 | 80 | 256 |

The working screen has 226 ten-option questions and 29 with fewer choices. Counts by number of options are 4 (4), 5 (3), 6 (2), 8 (9), 9 (11), 10 (226). A single shared ten-letter mask would allow invalid options.

### Counterevidence
These are dataset labels. They do not establish whether more reasoning helps Qwen. In experiments 5 and 6 the one-draw hindsight union was (51 + 71 + 27)/255 = 58.43%. This is diagnostic only. The 49 failed thinking outputs and one sample per mode make this unreliable as a forecast. The joint outcomes with the corrected decoder are unknown.

## Constrained answers preserve valid choices at the reasoning cap
### Evidence
Experiment 7 produced exactly one valid choice on all 256 development questions. The working sample had 9 correct among 40 capped traces and 143 among 215 natural closes. Every archived answer ID matched the scored letter.
### Counterevidence
One seed and prompt. The difference by termination type is observational. Earlier runs used a different prompt and cannot isolate how many past failures this protocol would have prevented.

## Shorter thinking can save more batch energy than its token reduction
### Evidence
In #9 versus #7, working-screen mean tokens fell 38.37% and GPU energy fell 61.04%. Accuracy fell 4.71 points. The answer pass reused 28.9% of its input tokens at 12K versus 10.6% at 32K.
### Counterevidence
One seed on one L40S at batch 64. Concurrent requests, cache pressure and long tails differ at batch 1. The comparison cannot isolate those effects.

## Fixed seeds do not ensure identical answers after regrouping
### Evidence
With the same 9B settings and GPU, the 128 margin-selected fresh reasoning answers in #14 differed from #9 on 42 letters. The corresponding counts were 44 for RouteLLM and 35 for random. Among the 61 common margin and random escalations, 18 answers differed. Six of nine net margin wins came from the overlap. The ranking reversed between paired replay and measured generation.
### Counterevidence
These comparisons change batching and execution order together. The mechanism is unresolved. Fixed-outcome replay isolates allocation for a single sample, while fresh policy runs measure actual GPU work. Neither establishes a general ranking.

## Direct confidence can identify a small group to answer cheaply
### Evidence
On the 63 highest-margin items, direct got 37 correct versus 38 with #9 thinking. With 192 escalations in #13 replay, margin retained 139 of 140 net correct compared to always thinking. RouteLLM and random totals were 133 and 131. #15 measured 21.58% less GPU energy per question than #9 at batch 64.
### Counterevidence
At 128 escalations, margin trailed both controls in replay and led in fresh runs. The #15 accuracy increase came from changed generations among the 192 thought-through items. Its physical follow-up was chosen after replay. No independent confirmation or batch-1 confidence threshold exists.
