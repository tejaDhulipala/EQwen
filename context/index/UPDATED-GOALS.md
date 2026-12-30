# Updated Research Goal

Read this file before planning research or implementation work. It records the current project focus.

## Current focus

Study inference-time techniques that improve accuracy per joule for local models running on the Mac mini, especially on tasks with long contexts and short answers.

## Evaluation implications

- Measure answer quality and energy use together; report the accuracy-per-joule tradeoff, not quality alone.
- Prioritize task and dataset designs where inputs are long and expected outputs are short.
- Keep comparisons fair: use consistent models, prompts, context lengths, decoding constraints, and measurement procedures across techniques.
- Treat latency, memory use, and energy as useful secondary measurements when available.
- Log every non-smoke-test ML experiment in `context/EXPERIMENT-LOG.md`; record supported general trends in `context/FINDINGS.md` and literature summaries in `context/LITERATURE.md`.
