# Purpose
**Summarize** literature reserach you do in this document. This file should be organized under headings by topic. For example, one heading could be about energy-aware routing strategies. Use bullet points and nested bullet points to write under each sub-heading. For citing, use markdown links where the link text is the in-text citation and the actual link is also included.

# Attention Mechanism (Example Heading)
- The attention mechanism can allow tokens to share context, and removing recurrent layers and only using attention can yeild 
SOTA results in lanaguage translation tasks. [Vaswani et al.](https://arxiv.org/pdf/1706.03762)

# Qwen3.5 decoding
- The [9B model card at the evaluated revision](https://huggingface.co/Qwen/Qwen3.5-9B/blob/c202236235762e1c871ad0ccb60c8ee5ba337b9a/README.md) recommends temperature 1, top-p 0.95, top-k 20, presence penalty 1.5 and repetition penalty 1 for general thinking and for non-thinking reasoning tasks.
  - Use the shared recommendation in a matched comparison to test whether it reduces repetition seen in experiment 2.
