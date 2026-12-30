"""Shared pieces for the overnight runs: pinned models, questions, grading, telemetry reading."""
import csv, json, os, re, subprocess, sys, time
from bisect import bisect_left, bisect_right
from collections import Counter, deque
from hashlib import file_digest, sha256
from itertools import islice
from pathlib import Path

os.environ['HF_HUB_OFFLINE'] = '1'
os.environ['TOKENIZERS_PARALLELISM'] = 'false'
ROOT = Path(__file__).resolve().parents[2]
V1 = ROOT / 'experiments/math500_mlx'
sys.path.insert(0, str(V1))
sys.path.insert(0, str(ROOT / 'experiments/energy_pilot'))
from decode import EOS, CLOSE, OPEN, SAMPLE, Engine, _MLXSteps, _require  # noqa: E402

WORK = ROOT / '.work/math500'
BASE = WORK / 'qwen'
WEIGHTS = {  # path, model.safetensors sha256, config.json sha256, bits
    'bf16': (BASE, 'f47f71177f32bcd101b7573ec9171e6a57f4f4d31148d38e382306f42996874b',
             '660db3b73d788119c04535e48cf9be5f55bc3100841a718637ae695b442f27dd', None),
    'q4': (WORK / 'qwen_4bit', '392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2',
           '15d3ac26c043ae477273ed5802ee0f0b33bb14f18c9d3dd70910c02d906e3f1f', 4),
    'q8': (WORK / 'qwen_8bit', '3ad5c96e0a476d4eee48e9f525d0ee0a3f1830b3e5b8e17b441de0661e921397',
           '9f387dcb1bf045cadb34a36e67569abd73c00e5322603df2b19d0c0f8cc9d240', 8),
}
ARMS = {'bf16': ('bf16', None), 'q4': ('q4', None), 'q8': ('q8', None), 'q4kv8': ('q4', 8)}
LAYERS, HEADS, HEAD_DIM, GROUP = 28, 8, 128, 64


def sha(path):
    with open(path, 'rb') as f:
        return file_digest(f, 'sha256').hexdigest()


class Model(Engine):
    """Pinned Qwen3-0.6B with chosen weight precision and KV cache precision (None = BF16 KVCache)."""

    def __init__(self, weights, kv_bits=None):
        import mlx.core as mx
        import mlx.nn as nn
        from mlx.utils import tree_flatten
        from mlx_lm.generate import generation_stream
        from mlx_lm.models.cache import KVCache, QuantizedKVCache
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.utils import load_model, load_tokenizer
        from importlib.metadata import version

        _require(mx.metal.is_available(), 'Metal is required')
        mx.set_default_device(mx.gpu)
        packages = {n: version(n) for n in ('mlx', 'mlx-lm', 'transformers', 'tokenizers')}
        _require(packages['mlx'] == '0.33.0' and packages['mlx-lm'] == '0.32.2', 'unexpected MLX versions')
        path, w_hash, c_hash, bits = WEIGHTS[weights]
        hashes = {str(path / 'model.safetensors'): sha(path / 'model.safetensors'),
                  str(path / 'config.json'): sha(path / 'config.json'),
                  str(BASE / 'tokenizer.json'): sha(BASE / 'tokenizer.json')}
        _require(list(hashes.values()) == [w_hash, c_hash,
                 'aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4'], f'hash mismatch {weights}')
        self._mx, self._stream, self._sampler = mx, generation_stream, make_sampler(**SAMPLE)
        self.kv_bits = kv_bits
        self.cache_type = QuantizedKVCache if kv_bits else KVCache
        self._model, config = load_model(path, trust_remote_code=False)
        _require(config['model_type'] == 'qwen3' and len(self._model.layers) == LAYERS, 'unexpected model')
        params = [v for _, v in tree_flatten(self._model.parameters())]
        mx.eval(params)
        dtypes = Counter(str(v.dtype) for v in params)
        if bits:
            modules = [m for m in self._model.modules()
                       if isinstance(m, (nn.QuantizedLinear, nn.QuantizedEmbedding))]
            _require(len(modules) == 197 and all((m.bits, m.group_size) == (bits, GROUP) for m in modules),
                     f'unexpected quantized modules for {weights}')
            _require(dtypes == {'mlx.core.bfloat16': 507, 'mlx.core.uint32': 197}, f'dtypes {dtypes}')
        else:
            _require(dtypes == {'mlx.core.bfloat16': 310}, f'dtypes {dtypes}')
        self._tokenizer = load_tokenizer(BASE, {'local_files_only': True, 'trust_remote_code': False},
                                         eos_token_ids=sorted(EOS))
        _require(set(self._tokenizer.eos_token_ids) == EOS, 'unexpected EOS')
        for marker, tid in (('<think>', OPEN), ('</think>', CLOSE)):
            _require(self._encode(marker) == [tid], f'unexpected id for {marker}')
        from decode import ANSWER_PREFIX
        self._prefix_ids = self._encode(ANSWER_PREFIX)
        self.info = dict(weights=weights, weight_bits=bits, kv_bits=kv_bits, model_path=str(path),
                         input_sha256=hashes, parameter_dtypes=dict(dtypes),
                         parameter_bytes=sum(p.nbytes for p in params), packages=packages,
                         sampling=SAMPLE, batch_size=1, clock='time.monotonic_ns',
                         decoder_sha256=sha(V1 / 'decode.py'))

    def _new_cache(self, model):
        if self.kv_bits:
            return [self.cache_type(group_size=GROUP, bits=self.kv_bits) for _ in model.layers]
        return [self.cache_type() for _ in model.layers]

    def validate_kv(self, cache):
        mx = self._mx
        _require(len(cache) == LAYERS and all(type(c) is self.cache_type and c.offset > 0 for c in cache),
                 'unexpected KV cache')
        sample = cache[0].keys
        if self.kv_bits:
            _require(all((c.bits, c.group_size) == (self.kv_bits, GROUP) for c in cache), 'KV settings')
            _require(sample[0].dtype == mx.uint32 and sample[0].shape[3] == HEAD_DIM * self.kv_bits // 32,
                     'KV storage')
        else:
            _require(sample.dtype == mx.bfloat16 and sample.shape[3] == HEAD_DIM, 'KV storage')
        return dict(type=self.cache_type.__name__, bits=self.kv_bits, offset=cache[0].offset)

    def infer(self, problem, seed, emit=lambda *a, **k: None, reasoning_cap=None, answer_cap=None):
        from decode import ANSWER_CAP, REASONING_CAP
        mx = self._mx
        mx.synchronize()
        mx.synchronize(self._stream)
        mx.reset_peak_memory()
        holder = {}

        engine = self

        class Steps(_MLXSteps):
            def validate_cache_dtype(self):  # the v1 check assumes a BF16 cache
                return engine.validate_kv(self.cache)

        def make():
            holder['s'] = Steps(self)
            return holder['s']
        with mx.stream(self._stream):
            mx.random.seed(seed)
            result = self._request(problem, seed, emit, lambda: False, True,
                                   reasoning_cap or REASONING_CAP, answer_cap or ANSWER_CAP, make)
        result['kv'] = self.validate_kv(holder['s'].cache)
        return result


def math500(count):
    dataset, order = WORK / 'test.jsonl', V1 / 'order.csv'
    _require(sha(dataset) == '35dc41080a3680858b27fa7e0533d2d547825316fc5dafe5d316f4ccc5a06132', 'dataset hash')
    _require(sha(order) == '02e86d55243c76cff1bcad849bbfd81bd69001fd1cea625933735136c5917b89', 'order hash')
    rows = dataset.read_text(encoding='utf-8').splitlines()
    items = []
    with order.open(newline='', encoding='utf-8') as f:
        for position, row in enumerate(islice(csv.DictReader(f), count), 1):
            item = json.loads(rows[int(row['source_row_zero_based'])])
            uid = item['unique_id']
            _require((int(row['position']), row['unique_id']) == (position, uid), 'order mismatch')
            _require(row['order_key'] == sha256(f'eqwen-math500-v1|42|{uid}'.encode()).hexdigest(), 'order key')
            seed = int(sha256(f'eqwen-decode-v1|42|0|{uid}'.encode()).hexdigest()[:8], 16)
            items.append(dict(position=position, unique_id=uid, problem=item['problem'],
                              answer=item['answer'], solution=item['solution'], seed=seed))
    return items


def grade(response, transition, finish_reason, reference, key):
    """Same grader and settings as Experiments 3 and 4 (report._grade)."""
    import report
    trial = dict(run_id=key[0], session_id=key[1], unique_id=key[2], replicate=0, attempt=0,
                 position=key[3], response=response, transition=transition, finish_reason=finish_reason)
    g = report._grade(trial, reference, True)
    return dict(correct=bool(g['correct']), status=g['status'], extracted=g['extracted_normalized'],
                reference=g['reference'], multiple_boxes=g['multiple_boxes'])


def degenerate(ids, window=512, distinct=16):
    """Pre-registered gibberish test: at most 16 distinct tokens in the last 512 sampled tokens."""
    tail = ids[-window:]
    return len(tail) >= window and len(set(tail)) <= distinct


class Tail:
    """Incrementally read a growing CSV; keep the last `keep` rows as (mid_ns, {col: float})."""

    def __init__(self, path, cols, keep):
        self.path, self.cols, self.rows, self.pos, self.header = Path(path), cols, deque(maxlen=keep), 0, None
        self.buf = ''

    def update(self):
        if not self.path.exists():
            return self
        with self.path.open() as f:
            f.seek(self.pos)
            data = f.read()
            self.pos = f.tell()
        self.buf += data
        lines = self.buf.split('\n')
        self.buf = lines.pop()
        for line in lines:
            parts = line.split(',')
            if self.header is None:
                self.header = parts
                continue
            r = dict(zip(self.header, parts))
            try:
                mid = (int(r['start_ns']) + int(r['end_ns'])) // 2
                self.rows.append((mid, {c: float(r[c]) for c in self.cols}, r))
            except (KeyError, ValueError):
                continue
        return self

    def last(self):
        return self.rows[-1] if self.rows else None


SMC_COLS = ['PDTR']
ZEUS_COLS = ['cpu_total_mj', 'gpu_mj', 'dram_mj', 'ane_mj', 'performance_cluster_mj',
             'efficiency_cluster_mj', 'gpu_sram_mj']


def window_energy(smc, zeus, a, b):
    """Joules in [a, b]: PDTR left-held from each reading's midpoint; Zeus counters prorated.
    Returns None unless both meters cover the window with no gap over 0.6 s (SMC) / 1.5 s (Zeus)."""
    def covered(rows, gap):
        mids = [m for m, _, _ in rows]
        if not mids or mids[0] > a or mids[-1] < b:
            return False
        # Every gap from the last reading at or before a to the first at or after b.
        span = mids[bisect_right(mids, a) - 1:bisect_left(mids, b) + 1]
        return len(span) >= 2 and all(y - x < gap * 1e9 for x, y in zip(span, span[1:]))
    if not (covered(smc.rows, 0.6) and covered(zeus.rows, 1.5)):
        return None
    out = {'pdtr': 0.0}
    s = list(smc.rows)
    for (l, x, _), (h, _, _) in zip(s, s[1:]):
        overlap = min(h, b) - max(l, a)
        if overlap > 0:
            out['pdtr'] += x['PDTR'] * overlap / 1e9
    z = list(zeus.rows)
    for col in ZEUS_COLS:
        out[col] = 0.0
    for (l, x, _), (h, y, _) in zip(z, z[1:]):
        overlap = min(h, b) - max(l, a)
        if overlap > 0:
            for col in ZEUS_COLS:
                out[col] += (y[col] - x[col]) / 1000 * overlap / (h - l)
    out['zeus_sum'] = out['cpu_total_mj'] + out['gpu_mj'] + out['dram_mj'] + out['ane_mj']
    out['seconds'] = (b - a) / 1e9
    return out


def thermal_limited():
    """True if macOS reports a thermal or CPU speed limit warning."""
    try:
        text = subprocess.run(['/usr/bin/pmset', '-g', 'therm'], capture_output=True, text=True, timeout=10).stdout
    except Exception:
        return False
    m = re.search(r'CPU_Speed_Limit\s*=\s*(\d+)', text)
    levels = [int(x) for x in re.findall(r'warning level set to (\d+)', text, flags=re.I)]
    return bool(m and int(m.group(1)) < 100) or any(level > 0 for level in levels)


def atomic_json(path, obj):
    tmp = Path(str(path) + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False))
    tmp.replace(path)
