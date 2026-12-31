# Qwen3-0.6B reasoning-length steering vector (within-question)

`qwen3-0.6b_within_question_long_minus_short.npy` is a float32 array of shape `(29, 1024)`:
one direction per residual-stream point of [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B).
Row 0 is the embedding output and row `l` (1-28) is the output of decoder block `l`, both before the final norm.

## How it was built

- **Questions:** 1,000 MATH train problems (Levels 2-4), 8 sampled answers each, thinking mode,
  temperature 0.6, top-p 0.95, top-k 20. The reasoning limit was 32,768 tokens and answers were capped at 2,048 tokens after `</think>`.
- **Correctness:** the boxed answer was checked against the reference, with symbolic matching. 920 questions have at least 2 correct
  answers. Only correct answers are used.
- **Activation position:** the residual stream at the **last thinking token**, i.e. the input position
  whose next-token prediction is `</think>`.
- **Per question:** take the longest and the shortest correct answer, measured in reasoning tokens. All 920 questions
  had a strict longest and shortest, so no ties occurred. Then take the difference `h_long - h_short`.
- **Vector:** the mean of those 920 differences, layer by layer:

  $$v^{l} = \frac{1}{|D|}\sum_{q \in D}\left(h^{l}_{\text{long},q} - h^{l}_{\text{short},q}\right)$$

  Each question contributes exactly one long and one short answer. The vector therefore equals
  `mean(longest answers) - mean(shortest answers)` over the same questions, and it is not confounded by question
  difficulty. The paper-style pooled direction (global shortest vs longest, Zhao et al. 2025, arXiv 2506.15647) is.
- On average, a question's longest correct answer had 3.64× the reasoning tokens of its shortest (median 2.72×).

`pairs.json` lists, for each question, which samples were used and their reasoning lengths.

## Use

The vector points from short to long reasoning. To shorten reasoning, add `-alpha * v[l]` to the output of
block `l`. Choose the layer and alpha on held-out data; this repo does not yet recommend values.
The norm grows with depth, from about 1 at block 5 to about 44 at block 28, so scale alpha per layer or normalise `v[l]`.

```python
import numpy as np
v = np.load("qwen3-0.6b_within_question_long_minus_short.npy")  # (29, 1024)
```

## Caveats

- The answers were generated in BF16 on a GPU. The residuals were extracted afterwards by a teacher-forced BF16 forward pass
  (`Qwen/Qwen3-0.6B` via transformers, `experiments/runpod_gen/grade_extract.py`). A spot check that recomputed one answer's
  residuals in MLX matched to within 3% in BF16 (cosine ≥ 0.9995 at every layer) and to within 6% with 8-bit weights.
- The vector has not been validated as a steering intervention yet. Its effect on length and accuracy is untested.
