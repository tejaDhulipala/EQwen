"""Experiment 10, laptop side: grade GPU-generated answers and extract BF16 residual streams for correct ones.

For each part-*.jsonl.gz in --src (copied from the pod), writes to --dst/<part stem>/:
  grades.jsonl     one line per answer: n, i, id, level, final_kind, finish, reasoning_tokens, answer_tokens, grade
  resid_final.npy  (k, 29, 1024) float32, residual stream at the final reasoning token (the token fed just
                   before '</think>' was sampled), correct answers only
  resid_prompt.npy (k, 29, 1024) float32, residual stream at the last prompt token ('\\n' after '<think>')
  index.json       row order of the two arrays: [[n, i], ...]
Axis 1 matches the Mac collector (Experiment 9): index 0 = embedding output, index k = output of block k
(1..28), before the final norm. Weights: Qwen/Qwen3-0.6B BF16 via transformers (teacher-forced forward).
Grading: the project grader (experiments/math500_quant/report.py, _grade), as in Experiments 3, 4 and 9.
Parts already done (index.json present) are skipped, so this can run repeatedly while parts arrive.
"""
import argparse, gzip, json, os, sys, time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'experiments' / 'math500_quant'))
import report  # noqa: E402


def grade(q, s, ref):
    trial = dict(run_id='exp10', session_id='gpu-bf16', unique_id=q['id'], replicate=0, attempt=s['i'],
                 position=q['n'], response=s['answer_text'], transition=s['final_kind'], finish_reason=s['finish'])
    g = report._grade(trial, ref, True)
    return dict(correct=bool(g['correct']), status=g['status'], extracted=g['extracted_normalized'],
                reference=g['reference'], multiple_boxes=g['multiple_boxes'])


class Extractor:
    def __init__(self, revision):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch = torch
        m = AutoModelForCausalLM.from_pretrained('Qwen/Qwen3-0.6B', revision=revision, dtype=torch.bfloat16,
                                                 attn_implementation='sdpa').cuda().eval()
        self.base = m.model
        self.states = []
        self.base.embed_tokens.register_forward_hook(lambda mod, i, o: self.states.append(o))
        for layer in self.base.layers:
            layer.register_forward_hook(lambda mod, i, o: self.states.append(o[0] if isinstance(o, tuple) else o))

    def __call__(self, ids, positions):
        torch = self.torch
        self.states = []
        with torch.no_grad():
            self.base(input_ids=torch.tensor([ids], device='cuda'), use_cache=False)
            out = torch.stack([s[0, positions, :] for s in self.states], dim=1)  # (len(positions), 29, 1024)
        assert out.shape[1] == 29, out.shape
        return out.float().cpu().numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--src', required=True)
    ap.add_argument('--dst', required=True)
    ap.add_argument('--questions', default=str(ROOT / 'experiments/runpod_gen/questions.jsonl'))
    ap.add_argument('--revision', default='main')
    ap.add_argument('--no-resid', action='store_true')
    a = ap.parse_args()
    qs = {}
    for line in open(a.questions):
        q = json.loads(line)
        qs[q['n']] = q
    ex = None if a.no_resid else Extractor(a.revision)
    src, dst = Path(a.src), Path(a.dst)
    for p in sorted(src.glob('part-*.jsonl.gz')):
        od = dst / p.name.split('.')[0]
        if (od / 'index.json').exists():
            continue
        od.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        rows, fin, pro, index = [], [], [], []
        for line in gzip.open(p, 'rt'):
            r = json.loads(line)
            q = qs[r['n']]
            ref = dict(answer=q['answer'], solution=q['solution'])
            prompt = q['prompt_ids']
            for s in r['samples']:
                g = grade(r, s, ref)
                rows.append(dict(n=r['n'], i=s['i'], id=r['id'], level=r['level'], final_kind=s['final_kind'],
                                 finish=s['finish'], reasoning_tokens=s['reasoning_tokens'],
                                 answer_tokens=s['answer_tokens'], grade=g))
                if ex and g['correct'] and s['final_kind'] == 'natural':
                    ids = prompt + s['reasoning_ids']
                    st = ex(ids, [len(ids) - 1, len(prompt) - 1])
                    fin.append(st[0])
                    pro.append(st[1])
                    index.append([r['n'], s['i']])
        with open(od / 'grades.jsonl', 'w') as f:
            f.writelines(json.dumps(x) + '\n' for x in rows)
        if ex:
            np.save(od / 'resid_final.npy', np.stack(fin) if fin else np.zeros((0, 29, 1024), np.float32))
            np.save(od / 'resid_prompt.npy', np.stack(pro) if pro else np.zeros((0, 29, 1024), np.float32))
        tmp = od / 'index.json.tmp'
        tmp.write_text(json.dumps(index))
        os.replace(tmp, od / 'index.json')
        c = sum(x['grade']['correct'] for x in rows)
        print(f'{p.name}: {len(rows)} answers, {c} correct, {len(index)} residuals, {time.time() - t0:.0f} s',
              flush=True)


if __name__ == '__main__':
    main()
