"""Core pieces for the steering-data collector: mlx-lm BatchGenerator (continuous batching) with a
residual-stream hook and per-answer counter-based random draws.

Hook. BatchGenerator calls model(inputs, cache=...). Wrap replaces that call with the Qwen3 forward
(embedding, 28 blocks, final norm, tied head) and, for one-token decode calls, keeps the residual of the
fed token at 29 points: embedding output, then each block output, before the final norm. A patched
GenerationBatch._step records (uids at call time, states) for each decode call. Prefill calls (more than
one token) only fill the cache.

Sampling. Same filters as mlx-lm make_sampler(temp 0.6, top_p 0.95, top_k 20): top-p, then top-k, then a
draw at temperature 0.6. The draw is Gumbel-max with noise from a hash of (answer seed, draw number,
token id), so each answer's draws depend only on its own seed and position, not on batch makeup.
"""
import sys
from pathlib import Path

import mlx.core as mx
import importlib
G = importlib.import_module('mlx_lm.generate')
from mlx_lm.models.base import create_attention_mask
from mlx_lm.sample_utils import apply_top_k, apply_top_p

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'overnight'))
from common import SAMPLE  # noqa: E402

assert SAMPLE == dict(temp=0.6, top_p=0.95, top_k=20, min_p=0.0, min_tokens_to_keep=1, xtc_probability=0.0), SAMPLE
TEMP, TOP_P, TOP_K = SAMPLE['temp'], SAMPLE['top_p'], SAMPLE['top_k']

_CUR = [None]   # (Wrap, uids) of the decode call being run


class Wrap:
    def __init__(self, model):
        self.model = model
        self.inner = model.model
        self.layers = self.inner.layers
        self.tied = model.args.tie_word_embeddings
        self.captured = None
        self.calls = []      # [(uids, states (B, 29, 1024))] since the last drain
        self.rows = {}       # uid -> row object with .seed and .draws

    def __call__(self, inputs, cache=None):
        h = self.inner.embed_tokens(inputs)
        mask = create_attention_mask(h, cache[0])
        if inputs.shape[1] > 1:                       # prefill: only the cache matters
            for layer, c in zip(self.layers, cache):
                h = layer(h, mask, c)
            return h
        states = [h[:, -1, :]]
        for layer, c in zip(self.layers, cache):
            h = layer(h, mask, c)
            states.append(h[:, -1, :])
        last = self.inner.norm(h[:, -1:, :])
        logits = self.inner.embed_tokens.as_linear(last) if self.tied else self.model.lm_head(last)
        self.captured = mx.stack(states, axis=1)
        return logits


_orig_step = G.GenerationBatch._step


def _step(self):
    m = self.model
    if not isinstance(m, Wrap):
        return _orig_step(self)
    _CUR[0] = (m, list(self.uids))
    out = _orig_step(self)
    st = m.captured
    mx.async_eval(st)
    m.calls.append((_CUR[0][1], st))
    _CUR[0] = None
    return out


G.GenerationBatch._step = _step

M1, M2, M3 = 0x9E3779B1, 0x85EBCA77, 0xC2B2AE3D


def uniform(seeds, counts, V):
    """(B,) uint32 seeds and counts -> (B, V) uniforms in (0, 1), from a murmur3-style integer hash."""
    s = seeds.astype(mx.uint32)[:, None]
    c = counts.astype(mx.uint32)[:, None]
    i = mx.arange(V, dtype=mx.uint32)[None, :]
    x = (s * mx.array(M1, mx.uint32)) ^ (c * mx.array(M2, mx.uint32)) ^ (i * mx.array(M3, mx.uint32))
    x = x ^ (x >> 16)
    x = x * mx.array(0x7FEB352D, mx.uint32)
    x = x ^ (x >> 15)
    x = x * mx.array(0x846CA68B, mx.uint32)
    x = x ^ (x >> 16)
    return ((x >> 8).astype(mx.float32) + 0.5) * (1.0 / (1 << 24))


def sampler(logprobs):
    """Same tokens as top-p 0.95 then top-k 20 on the full vocabulary, without sorting it: top-p keeps a
    prefix of the probability-sorted vocabulary, so its intersection with the top 20 is the first r of
    the top 20 whose higher-ranked mass is below 0.95. Noise is hashed per token id, so the draw equals
    Gumbel-max over the full filtered vocabulary."""
    m, uids = _CUR[0]
    rows = [m.rows[u] for u in uids]
    seeds = mx.array([r.seed for r in rows], dtype=mx.uint32)
    counts = mx.array([r.draws for r in rows], dtype=mx.uint32)
    for r in rows:
        r.draws += 1
    lp = logprobs.astype(mx.float32)
    lp = lp - mx.logsumexp(lp, axis=-1, keepdims=True)
    idx = mx.argpartition(-lp, kth=TOP_K - 1, axis=-1)[:, :TOP_K]
    vals = mx.take_along_axis(lp, idx, axis=-1)
    order = mx.argsort(-vals, axis=-1)
    idx = mx.take_along_axis(idx, order, axis=-1)
    vals = mx.take_along_axis(vals, order, axis=-1)
    probs = mx.exp(vals)
    above = mx.cumsum(probs, axis=-1) - probs              # mass of higher-ranked tokens
    keep = above < TOP_P
    noise = -mx.log(-mx.log(uniform_at(seeds, counts, idx.astype(mx.uint32))))
    score = mx.where(keep, vals * (1.0 / TEMP) + noise, -float('inf'))
    pick = mx.argmax(score, axis=-1, keepdims=True)
    return mx.take_along_axis(idx, pick, axis=-1)[:, 0].astype(mx.uint32)


def uniform_at(seeds, counts, ids):
    """uniform() evaluated only at the given (B, K) token ids."""
    s = seeds.astype(mx.uint32)[:, None]
    c = counts.astype(mx.uint32)[:, None]
    x = (s * mx.array(M1, mx.uint32)) ^ (c * mx.array(M2, mx.uint32)) ^ (ids * mx.array(M3, mx.uint32))
    x = x ^ (x >> 16)
    x = x * mx.array(0x7FEB352D, mx.uint32)
    x = x ^ (x >> 15)
    x = x * mx.array(0x846CA68B, mx.uint32)
    x = x ^ (x >> 16)
    return ((x >> 8).astype(mx.float32) + 0.5) * (1.0 / (1 << 24))


def sampler_full(logprobs):
    """Reference: full-vocabulary filters (mlx-lm apply_top_p, apply_top_k) and full-vocabulary noise."""
    m, uids = _CUR[0]
    rows = [m.rows[u] for u in uids]
    seeds = mx.array([r.seed for r in rows], dtype=mx.uint32)
    counts = mx.array([r.draws for r in rows], dtype=mx.uint32)
    for r in rows:
        r.draws += 1
    lp = apply_top_k(apply_top_p(logprobs, TOP_P), TOP_K)
    g = -mx.log(-mx.log(uniform(seeds, counts, lp.shape[-1])))
    return mx.argmax(lp.astype(mx.float32) * (1.0 / TEMP) + g, axis=-1).astype(mx.uint32)


class Lane:
    """One BatchGenerator. Rows are objects with seed, draws, uid, lane, prev, curr."""

    def __init__(self, name, model, max_rows, prefill_step=2048):
        self.name = name
        self.w = Wrap(model)
        self.gen = G.BatchGenerator(self.w, max_tokens=1 << 20, sampler=sampler,
                                    completion_batch_size=max_rows, prefill_batch_size=min(8, max_rows),
                                    prefill_step_size=prefill_step)
        self.rows = []

    def add(self, row, tokens, cache=None):
        uid = self.gen.insert([tokens], caches=[cache] if cache is not None else None)[0]
        row.uid, row.lane = uid, self
        self.w.rows[uid] = row
        self.rows.append(row)

    def drop(self, row, keep_cache=False):
        got = self.gen.remove([row.uid], return_prompt_caches=keep_cache)
        del self.w.rows[row.uid]
        self.rows.remove(row)
        row.lane = None
        return got.get(row.uid) if keep_cache else None

    def drain(self):
        """Advance each row's (prev, curr) residual references through the decode calls just run."""
        for uids, st in self.w.calls:
            for i, u in enumerate(uids):
                r = self.w.rows.get(u)
                if r is None:
                    continue
                r.prev, r.curr = r.curr, (st, i)
                r.pending = True
                if r.prompt_ref is None:
                    r.prompt_ref = (st, i)
        self.w.calls.clear()

    def step(self):
        _, gen = self.gen.next()
        self.drain()
        return gen

    def usage(self):
        """Padded cache tokens: rows x longest row (BatchKVCache left-pads to the longest)."""
        return len(self.rows) * max((r.length() for r in self.rows), default=0)
