"""Convert the 7,500 MATH training problems (EleutherAI/hendrycks_math parquet) to JSONL.

Step 1 (download, system curl):
  for c in algebra counting_and_probability geometry intermediate_algebra number_theory prealgebra precalculus; do
    curl -sfL -o .work/math_train/parquet/$c.parquet \
      https://huggingface.co/datasets/EleutherAI/hendrycks_math/resolve/main/$c/train-00000-of-00001.parquet; done
Step 2: .work/dlvenv/bin/python experiments/overnight/fetch_math_train.py   (separate venv with pyarrow)
The reference answer is the last valid top-level \\boxed{} in the solution, found with the MATH-500 grader's parser.
"""
import hashlib, json, sys
from pathlib import Path
import pyarrow.parquet as pq
sys.path.insert(0, 'experiments/math500_mlx')
import importlib.util, re
# Load only the box parser, without the report's heavy imports.
src = Path('experiments/math500_mlx/report.py').read_text()
ns = {'re': re}
exec(re.search(r'LATEX_TOKEN = .*?\n', src).group(0), ns)
exec(src[src.index('def _boxes(response):'):src.index('def _math_span(')], ns)
_boxes = ns['_boxes']

CONFIGS = ['algebra', 'counting_and_probability', 'geometry', 'intermediate_algebra',
           'number_theory', 'prealgebra', 'precalculus']
rows = []
for config in CONFIGS:
    table = pq.read_table(f'.work/math_train/parquet/{config}.parquet').to_pylist()
    for i, row in enumerate(table):
        boxes = [b for b in _boxes(row['solution']) if b['status'] == 'valid_box']
        rows.append(dict(id=f'train/{config}/{i}', subject=config, level=row['level'], type=row['type'],
                         problem=row['problem'], solution=row['solution'],
                         answer=boxes[-1]['raw'].strip() if boxes else None))
    print(config, len(table))
test = {json.loads(x)['problem'].strip() for x in Path('.work/math500/test.jsonl').read_text().splitlines()}
out = Path('.work/math_train/train.jsonl')
out.write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in rows))
print('rows', len(rows), 'no_answer', sum(r['answer'] is None for r in rows),
      'math500_overlap', sum(r['problem'].strip() in test for r in rows),
      'sha256', hashlib.sha256(out.read_bytes()).hexdigest())
