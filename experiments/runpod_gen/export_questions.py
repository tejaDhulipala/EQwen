"""Export the Experiment 9 question order with exact prompt token ids (CPU, tokenizer only).
Output: experiments/runpod_gen/questions.jsonl, one row per question in rotation order (L2, L3, L4, ...)."""
import json, sys
from hashlib import sha256
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments/math500_mlx'))
sys.path.insert(0, str(ROOT / 'experiments/overnight'))
from decode import INSTRUCTION, OPEN_TEXT  # noqa: E402
from common import BASE, sha  # noqa: E402
from mlx_lm.utils import load_tokenizer  # noqa: E402

TRAIN = ROOT / '.work/math_train/train.jsonl'
assert sha(TRAIN) == 'c6428771c7eaf1b33ad0446f7f3ecb68929b0764b32823368b99891f00a2fbb4'
tok = load_tokenizer(BASE)
rows = [json.loads(x) for x in TRAIN.read_text().splitlines()]
LEVELS = ['Level 2', 'Level 3', 'Level 4']
by = {L: sorted([r for r in rows if r['level'] == L and r['answer']],
                key=lambda r: sha256(f"eqwen-steer-v1|42|{r['id']}".encode()).hexdigest()) for L in LEVELS}
n = min(len(v) for v in by.values())
items = [by[L][k] for k in range(n) for L in LEVELS]
out = Path(__file__).with_name('questions.jsonl')
with out.open('w') as f:
    for i, r in enumerate(items):
        user = r['problem'] + "\n\n" + INSTRUCTION
        header = tok.apply_chat_template([{"role": "user", "content": user}], tokenize=False,
                                         add_generation_prompt=True, enable_thinking=True)
        assert header == f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        rendered = header + OPEN_TEXT + "\n"
        ids = tok.encode(rendered, add_special_tokens=False)
        assert tok.decode(ids) == rendered
        f.write(json.dumps(dict(n=i, id=r['id'], level=r['level'], subject=r['subject'], answer=r['answer'],
                                solution=r['solution'], prompt_ids=ids, prompt_text=rendered)) + '\n')
print(len(items), out, sha(out))
