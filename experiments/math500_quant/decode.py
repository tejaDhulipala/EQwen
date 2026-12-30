"""Qwen3 BF16 decoding and unscored preflight for the MATH-500 protocol."""

from collections import Counter
from hashlib import file_digest, sha256
from importlib.metadata import version
from inspect import getfile
import json
import math
import os
from pathlib import Path
import platform
import sys
from time import monotonic_ns
from uuid import uuid4


REASONING_CAP = 8192
ANSWER_CAP = 2048
CONTEXT_LIMIT = 32768
PREFILL_CHUNK = 2048
CHECKPOINT_INTERVAL = 128
OPEN, CLOSE = 151667, 151668
EOS = frozenset((151643, 151645))
OPEN_TEXT, CLOSE_TEXT = "<think>", "</think>"
ANSWER_PREFIX = "\n\nThe final answer is \\boxed{"
INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
SAMPLE = dict(temp=0.6, top_p=0.95, top_k=20, min_p=0.0,
              min_tokens_to_keep=1, xtc_probability=0.0)
# The only intended difference from experiments/math500_mlx is the weights.
BITS = int(os.environ["EQWEN_BITS"])
WEIGHTS = {4: ("73e3e38d981303bc594367cd910ea6eb48349da8",
               "392e8d466d56100ada00eb82031fb854297fc9e389b7d303eba3af114e87bce2"),
           8: ("11de96878523501bcaa86104e3c186de07ff9068",
               "3ad5c96e0a476d4eee48e9f525d0ee0a3f1830b3e5b8e17b441de0661e921397")}[BITS]
DEBUG_PATH = Path(__file__).resolve().parents[2] / ".work/math500/decode_debug.json"


def _require(condition, message):
    if not condition:
        raise RuntimeError(message)


def _write_debug(report):
    DEBUG_PATH.parent.mkdir(parents=True, exist_ok=True)
    temp = DEBUG_PATH.with_suffix(".tmp")
    with temp.open("w", encoding="utf-8") as file:
        json.dump(report, file, ensure_ascii=False, indent=2)
        file.flush()
        os.fsync(file.fileno())
    temp.replace(DEBUG_PATH)


class _MLXSteps:
    """Own a single request's KV cache and normalize logits like generate_step."""

    def __init__(self, engine):
        self.mx = engine._mx
        self.stream = engine._stream
        self.model = engine._model
        self.cache = engine._new_cache(engine._model)
        self.sampler = engine._sampler

    def peak_memory(self):
        return self.mx.get_peak_memory()

    def offsets(self):
        return [layer.offset for layer in self.cache]

    def feed(self, tokens):
        if isinstance(tokens, list):
            tokens = self.mx.array(tokens)
        return self.model(tokens[None], cache=self.cache)[:, -1, :]

    def sync(self, *values):
        self.mx.eval([layer.state for layer in self.cache], *values)
        self.mx.synchronize(self.stream)

    def validate_cache_dtype(self):
        _require(all(tensor.dtype == self.mx.bfloat16
                     for layer in self.cache for tensor in (layer.keys, layer.values)),
                 "Expected BF16 keys and values in every layer")

    def prefill_head(self, ids):
        # Leave the last token for the same forward shape as native MLX-LM.
        for start in range(0, len(ids) - 1, PREFILL_CHUNK):
            self.feed(ids[start:min(start + PREFILL_CHUNK, len(ids) - 1)])
            self.mx.eval([layer.state for layer in self.cache])
            self.mx.clear_cache()

    def prefill(self, ids):
        self.prefill_head(ids)
        logits = self.feed(ids[-1:])
        self.sync(logits)
        return logits

    def draw(self, logits):
        return self.sampler(logits - self.mx.logsumexp(logits, keepdims=True))

    def queue(self, token):
        self.mx.async_eval(token, self.key())

    @staticmethod
    def read(token):
        return token.item()

    def key(self):
        return self.mx.random.state[0]

    @staticmethod
    def key_value(key):
        return key.tolist()

    def restore(self, key):
        # MLX maps a uint64 seed to the two uint32 key words, high word first.
        high, low = self.key_value(key)
        self.mx.random.seed((high << 32) | low)


class _Lookahead:
    """Keep at most one unused draw and never feed it on phase exit."""

    def __init__(self, steps, logits, pipelined):
        self.steps = steps
        self.pipelined = pipelined
        self.current = steps.draw(logits)
        self.next = None
        self.saved_key = None
        if pipelined:
            steps.queue(self.current)

    def read(self, has_next):
        if self.pipelined and has_next:
            self.saved_key = self.steps.key()
            self.next = self.steps.draw(self.steps.feed(self.current))
            self.steps.queue(self.next)
        return self.steps.read(self.current)

    def advance(self):
        if self.next is None:
            self.current = self.steps.draw(self.steps.feed(self.current))
        else:
            self.current, self.next = self.next, None

    def finish(self, phase, cause):
        if self.next is None:
            self.steps.feed(self.current)
            self.steps.sync()
            return None
        self.steps.sync(self.next)
        discarded = self.steps.read(self.next)
        self.steps.restore(self.saved_key)
        self.next = None
        return dict(phase=phase, cause=cause, token_id=discarded,
                    cache_offsets=self.steps.offsets(),
                    restored_rng_key=self.steps.key_value(self.steps.key()))


class Engine:
    """One resident model, with a fresh unquantized cache and seed per request."""

    def __init__(self, model_path: Path):
        _require(sys.version_info[:2] == (3, 13), "Decode requires Python 3.13")
        _require(version("mlx-lm") == "0.32.2", "Decode requires MLX-LM 0.32.2")
        import mlx.core as mx

        _require(mx.metal.is_available(), "Decode requires Metal")
        mx.set_default_device(mx.gpu)
        from mlx.utils import tree_flatten
        from mlx_lm.generate import generate_step, generation_stream
        from mlx_lm.models.cache import KVCache, make_prompt_cache
        from mlx_lm.sample_utils import make_sampler
        from mlx_lm.utils import load_model, load_tokenizer

        self._mx = mx
        self._stream = generation_stream
        self._generate_step = generate_step
        self._new_cache = make_prompt_cache
        self._sampler = make_sampler(**SAMPLE)
        path = Path(model_path).resolve(strict=True)
        _require(path.is_dir(), "Expected a local Qwen3 BF16 model directory")

        mx.synchronize()
        start = monotonic_ns()
        self._model, config = load_model(path, trust_remote_code=False)
        mx.synchronize()
        model_end = monotonic_ns()
        self._tokenizer = load_tokenizer(
            path, {"trust_remote_code": False, "local_files_only": True},
            eos_token_ids=config.get("eos_token_id"),
        )
        tokenizer_end = monotonic_ns()

        _require(config.get("model_type") == "qwen3" and
                 config.get("hidden_size") == 1024 and config.get("num_hidden_layers") == 28,
                 "Expected Qwen3-0.6B")
        _require(config.get("quantization") == {"group_size": 64, "bits": BITS},
                 f"Expected uniform {BITS}-bit weights with group size 64")
        params = [tensor for _, tensor in tree_flatten(self._model.parameters())]
        _require(params and {tensor.dtype for tensor in params} == {mx.bfloat16, mx.uint32},
                 "Expected packed weights with BF16 scales")
        cache = make_prompt_cache(self._model)
        _require(len(cache) == 28 and all(type(layer) is KVCache for layer in cache),
                 "Expected 28 native, unbounded KVCache layers")
        _require(set(self._tokenizer.eos_token_ids) == EOS, "Unexpected tokenizer EOS IDs")
        for marker, expected in ((OPEN_TEXT, OPEN), (CLOSE_TEXT, CLOSE),
                                 ("<|endoftext|>", 151643), ("<|im_end|>", 151645)):
            _require(self._encode(marker) == [expected], f"Unexpected IDs for {marker}")
        self._prefix_ids = self._encode(ANSWER_PREFIX)
        _require(self._decode(self._prefix_ids) == ANSWER_PREFIX,
                 "Shared answer prefill must round-trip exactly")
        self.prompt("What is 1 + 1?")
        input_hashes = {}
        for file in sorted(path.iterdir()):
            if file.is_file() and (file.suffix in {".json", ".jinja", ".safetensors"}
                                   or file.name == "tokenizer.model"):
                with file.open("rb") as source:
                    input_hashes[file.name] = file_digest(source, "sha256").hexdigest()
        _require(input_hashes.get("model.safetensors") ==
                 WEIGHTS[1],
                 "Weights do not match the pinned Qwen3-0.6B checkpoint")
        _require(input_hashes.get("tokenizer.json") ==
                 "aeb13307a71acd8fe81861d94ad54ab689df773318809eed3cbe794b4492dae4",
                 "Tokenizer does not match the pinned Qwen3-0.6B checkpoint")

        self.info = dict(
            model_path=str(path), model_type="qwen3", model_revision=WEIGHTS[0], weight_bits=BITS, weight_group_size=64,
            model_load_ns=model_end - start, tokenizer_load_ns=tokenizer_end - model_end,
            input_sha256=input_hashes, python=sys.version, python_executable=sys.executable,
            packages={name: version(name) for name in ("mlx", "mlx-lm", "transformers", "tokenizers")},
            system=platform.platform(), machine=platform.machine(), device=str(mx.default_device()),
            device_info=mx.device_info(), parameter_dtypes=dict(Counter(str(t.dtype) for t in params)),
            parameter_count=sum(t.size for t in params), parameter_bytes=sum(t.nbytes for t in params),
            cache_type=KVCache.__name__, cache_layers=len(cache), cache_dtype="bfloat16",
            kv_quantization=None,
            sampling=dict(SAMPLE), sampler_sha256=sha256(Path(getfile(make_sampler)).read_bytes()).hexdigest(),
            chat_template=self._tokenizer.chat_template, eos_ids=sorted(EOS),
            open_id=OPEN, close_id=CLOSE, answer_prefix=ANSWER_PREFIX, answer_prefix_ids=self._prefix_ids,
            context_limit=CONTEXT_LIMIT, prefill_chunk=PREFILL_CHUNK, batch_size=1,
            reasoning_cap=REASONING_CAP, answer_cap=ANSWER_CAP,
            log_token_confidence=False, log_token_entropy=False,
        )

    def _encode(self, text):
        return self._tokenizer.encode(text, add_special_tokens=False)

    def _decode(self, ids):
        return self._tokenizer.decode(ids, skip_special_tokens=False,
                                      clean_up_tokenization_spaces=False)

    def prompt(self, problem: str) -> tuple[str, str, list[int]]:
        user = problem + "\n\n" + INSTRUCTION
        header = self._tokenizer.apply_chat_template(
            [{"role": "user", "content": user}], tokenize=False,
            add_generation_prompt=True, enable_thinking=True,
        )
        expected = f"<|im_start|>user\n{user}<|im_end|>\n<|im_start|>assistant\n"
        _require(header == expected, "Tokenizer rendered an unexpected chat prefix")
        rendered = header + OPEN_TEXT + "\n"
        ids = self._encode(rendered)
        opening = self._encode(OPEN_TEXT + "\n")
        _require(ids[-len(opening):] == opening and self._decode(ids) == rendered,
                 "Prompt IDs do not preserve the exact rendered text")
        _require(len(ids) + REASONING_CAP + 1 + len(self._prefix_ids) + ANSWER_CAP <= CONTEXT_LIMIT,
                 "Prompt and decode budgets exceed the operational context limit")
        return user, rendered, ids

    def run(self, problem: str, seed: int, emit, abort, *,
            pipelined: bool = True, reasoning_cap: int = REASONING_CAP,
            answer_cap: int = ANSWER_CAP) -> dict:
        """Run one request. Smaller budgets are available for preflight."""
        _require(1 <= reasoning_cap <= REASONING_CAP and 1 <= answer_cap <= ANSWER_CAP,
                 "Invalid decode budgets")
        _require(0 <= seed <= 0xffffffff, "Expected an unsigned 32-bit seed")
        mx = self._mx
        mx.synchronize()
        mx.synchronize(self._stream)
        mx.reset_peak_memory()
        with mx.stream(self._stream):
            mx.random.seed(seed)
            return self._request(
                problem, seed, emit, abort, pipelined, reasoning_cap, answer_cap,
                lambda: _MLXSteps(self),
            )

    def _request(self, problem, seed, emit, abort, pipelined, reasoning_cap,
                 answer_cap, make_steps):
        start = monotonic_ns()
        phase = "prompt"
        phase_start = start
        phases, checkpoints, injections, discarded_draws = {}, [], [], []
        reasoning_ids, answer_ids, sampled_ids, sampled_phases = [], [], [], []
        unexpected_tags, boundaries = [], []
        context_length = 0
        closure = None
        eos_id = None
        force_id = None
        forced = False
        first_token_ns = first_answer_token_ns = None
        steps = None
        cursor = None
        user = rendered = ""
        prompt_ids = []
        shared_prefix_applied = False

        def switch(next_phase, now=None):
            nonlocal phase, phase_start
            now = monotonic_ns() if now is None else now
            phases[phase] = [phase_start, now]
            phase, phase_start = next_phase, now

        def event(kind, **fields):
            base = dict(time_ns=monotonic_ns(), phase=phase, context_length=context_length,
                        phase_tokens=len(answer_ids if phase == "answer" else reasoning_ids)
                        if phase in ("reasoning", "answer") else 0)
            if kind == "checkpoint":
                checkpoints.append(base.copy())
            emit(kind, **base, reasoning_ids=reasoning_ids.copy(), answer_ids=answer_ids.copy(),
                 **fields)

        def check_cache(label):
            offsets = steps.offsets()
            _require(offsets and all(offset == context_length for offset in offsets),
                     f"{label}: KV offsets {offsets} differ from context {context_length}")
            boundaries.append(dict(label=label, context_length=context_length, cache_offsets=offsets,
                                   rng_key=steps.key_value(steps.key())))

        def decode_phase(logits, cap, body):
            nonlocal context_length, first_token_ns, first_answer_token_ns, eos_id, cursor
            if abort():
                return "interrupted"
            cursor = _Lookahead(steps, logits, pipelined)
            for index in range(cap):
                token = cursor.read(index + 1 < cap)
                context_length += 1
                sampled_ids.append(token)
                sampled_phases.append(phase)
                now = monotonic_ns()
                if first_token_ns is None:
                    first_token_ns = now
                if phase == "answer" and first_answer_token_ns is None:
                    first_answer_token_ns = now
                if token in EOS:
                    eos_id = token
                    cause = "early_eos" if phase == "reasoning" else "eos"
                elif phase == "reasoning" and token == CLOSE:
                    cause = "natural"
                else:
                    body.append(token)
                    if token in (OPEN, CLOSE):
                        unexpected_tags.append(dict(phase=phase, token_id=token,
                                                    context_offset=context_length - 1))
                    cause = None
                if (index + 1) % CHECKPOINT_INTERVAL == 0:
                    event("checkpoint", cache_offsets=steps.offsets())
                if cause is None:
                    if phase == "reasoning" and abort():
                        cause = "interrupted"
                    elif index + 1 == cap:
                        cause = "forced" if phase == "reasoning" else "answer_cap"
                    elif phase == "answer" and abort():
                        cause = "interrupted"
                if cause is not None:
                    return cause
                cursor.advance()
            raise RuntimeError("Decode phase did not terminate")

        def drain(cause):
            nonlocal cursor
            if cursor is not None:
                discarded = cursor.finish(phase, cause)
                cursor = None
                if discarded is not None:
                    discarded_draws.append(discarded)
                    event("discarded_draw", **{k: v for k, v in discarded.items() if k != "phase"})
            check_cache(cause)

        def request_force():
            nonlocal force_id
            force_id = uuid4().hex
            text = rendered + self._decode(reasoning_ids)
            details = dict(force_id=force_id, trigger="reasoning_cap", body_count=len(reasoning_ids),
                           preceding_token_id=reasoning_ids[-1], token_offset=context_length,
                           byte_offset=len(text.encode("utf-8")), ids=[CLOSE], text=CLOSE_TEXT)
            event("force_requested", **details, cache_offsets=steps.offsets())
            return details

        def inject(kind, ids, text, byte_offset, force_details=None):
            nonlocal context_length, forced, closure
            before = steps.offsets()
            token_offset = context_length
            inject_start = monotonic_ns()
            logits = steps.feed(ids)
            if kind == "force_applied":
                steps.sync()
            else:
                steps.sync(logits)
            inject_end = monotonic_ns()
            context_length += len(ids)
            if kind == "force_applied":
                forced = True
                closure = "forced"
            record = dict(ids=ids.copy(), text=text, utf8_hex=text.encode("utf-8").hex(),
                          token_offset=token_offset, byte_offset=byte_offset, start_ns=inject_start,
                          end_ns=inject_end, duration_ns=inject_end - inject_start,
                          cache_offsets_before=before, cache_offsets_after=steps.offsets())
            if force_details is not None:
                record.update({key: force_details[key] for key in
                               ("force_id", "trigger", "body_count", "preceding_token_id")})
            injections.append(dict(kind=kind, **record))
            event(kind, **record)
            check_cache(kind)
            return logits

        try:
            user, rendered, prompt_ids = self.prompt(problem)
            switch("prefill")
            steps = make_steps()
            logits = steps.prefill(prompt_ids)
            context_length = len(prompt_ids)
            steps.validate_cache_dtype()
            check_cache("prefill")
            event("prefill_complete")
            switch("reasoning")

            cause = decode_phase(logits, reasoning_cap, reasoning_ids)
            force_details = request_force() if cause == "forced" else None
            drain(cause)
            reasoning_end = cause
            finish = cause
            if cause == "early_eos":
                event("eos", token_id=eos_id, early=True)
            elif cause in ("natural", "forced"):
                if cause == "natural":
                    closure = "natural"
                    event("natural_closure", token_id=CLOSE, token_offset=context_length - 1,
                          cache_offsets=steps.offsets())
                elif not abort():
                    switch("forced_transition")
                    inject("force_applied", [CLOSE], CLOSE_TEXT, force_details["byte_offset"],
                           force_details)
                else:
                    event("force_aborted", **force_details, cache_offsets=steps.offsets())

                if closure is None or abort():
                    finish = "interrupted"
                else:
                    switch("answer_prefill")
                    prefix_offset = len((rendered + self._decode(reasoning_ids) + CLOSE_TEXT).encode("utf-8"))
                    logits = inject("answer_prefill", self._prefix_ids, ANSWER_PREFIX, prefix_offset)
                    shared_prefix_applied = True
                    switch("answer")
                    finish = decode_phase(logits, answer_cap, answer_ids)
                    drain(finish)
                    if finish == "eos":
                        event("eos", token_id=eos_id, early=False)
                    elif finish == "answer_cap":
                        event("answer_cap")
            interrupted = finish == "interrupted"
            if interrupted:
                event("stop", force_id=force_id, forced=forced)
            switch("detokenize")
            reasoning = self._decode(reasoning_ids)
            response = self._decode(self._prefix_ids + answer_ids) if shared_prefix_applied else ""
            transcript = rendered + reasoning + (CLOSE_TEXT if closure is not None else "") + response
            if eos_id is not None:
                transcript += self._decode([eos_id])
            peak_memory = steps.peak_memory()
            end = monotonic_ns()
            switch("complete", end)
            transition = finish if finish in ("interrupted", "early_eos") else closure
            event("interrupted_attempt" if interrupted else "completion",
                  transition=transition, finish_reason=finish, forced=forced)

            phase_tokens = dict(prefill=len(prompt_ids), reasoning=len(reasoning_ids),
                                forced_transition=int(forced),
                                answer_prefill=len(self._prefix_ids) if shared_prefix_applied else 0,
                                answer=len(answer_ids))
            duration = {name: stop - begin for name, (begin, stop) in phases.items()}
            model_phases = ("prefill", "reasoning", "forced_transition", "answer_prefill", "answer")
            response_start = phases.get("answer_prefill", [None])[0]
            sampled_counts = dict(Counter(sampled_phases))
            return dict(
                user_text=user, rendered_text=rendered, prompt_ids=prompt_ids, seed=seed,
                pipelined=pipelined, reasoning_cap=reasoning_cap, answer_cap=answer_cap,
                reasoning_ids=reasoning_ids, answer_ids=answer_ids, sampled_ids=sampled_ids,
                sampled_phases=sampled_phases, reasoning=reasoning, response=response,
                transcript=transcript, forced=forced, force_id=force_id, transition=transition,
                closure=closure, finish_reason=finish, reasoning_finish_reason=reasoning_end,
                partial=interrupted, early_eos=finish == "early_eos", eos_id=eos_id,
                answer_truncated=finish == "answer_cap", natural_delimiter_count=int(closure == "natural"),
                eos_count=int(eos_id is not None), sampled_count=len(sampled_ids),
                sampled_phase_tokens=sampled_counts,
                completion_text_tokens=len(reasoning_ids) + len(answer_ids),
                injected_count=sum(len(row["ids"]) for row in injections), injections=injections,
                unexpected_tags=unexpected_tags, context_length=context_length,
                cache_offsets=steps.offsets(), cache_boundaries=boundaries,
                rng_key=steps.key_value(steps.key()), discarded_draws=discarded_draws,
                start_ns=start, end_ns=end, elapsed_ns=end - start, phases=phases,
                phase_durations_ns=duration, phase_tokens=phase_tokens, checkpoints=checkpoints,
                model_window_ns=sum(duration.get(name, 0) for name in model_phases),
                first_token_ns=first_token_ns, first_answer_token_ns=first_answer_token_ns,
                ttft_ns=None if first_token_ns is None else first_token_ns - start,
                time_to_first_answer_ns=None if first_answer_token_ns is None else first_answer_token_ns - start,
                answer_ttft_ns=None if first_answer_token_ns is None else first_answer_token_ns - response_start,
                peak_active_memory_bytes=peak_memory,
            )
        except Exception as exc:
            try:
                if steps is not None:
                    steps.sync()
                    if cursor is not None and cursor.next is not None:
                        steps.restore(cursor.saved_key)
                event("error", error_type=type(exc).__name__, message=str(exc),
                      force_id=force_id, forced=forced)
            except Exception as secondary:
                exc.add_note(f"While draining or recording decoder error: {secondary}")
            raise

    def _fixed_decode(self, prompt_ids, seed, mode, count=256):
        mx = self._mx
        with mx.stream(self._stream):
            mx.synchronize(self._stream)
            mx.random.seed(seed)
            steps = _MLXSteps(self)
            steps.prefill_head(prompt_ids)
            mx.synchronize(self._stream)
            tail = mx.array(prompt_ids[-1:])
            ids = []
            extra_draws = []
            if mode == "native":
                sampler_calls = 0
                accepted_key = None

                def sample(logprobs):
                    nonlocal sampler_calls, accepted_key
                    sampler_calls += 1
                    if sampler_calls == count + 1:
                        accepted_key = steps.key()
                    token = self._sampler(logprobs)
                    if sampler_calls == count + 1:
                        extra_draws.append(token)
                    return token

                # generate_step yields raw IDs and does not stop at EOS. Exhaust
                # it so the native lookahead and final housekeeping are measured.
                start = monotonic_ns()
                for token, _ in self._generate_step(
                    tail, self._model, stream=self._stream,
                    max_tokens=count, sampler=sample, prompt_cache=steps.cache,
                    prefill_step_size=PREFILL_CHUNK,
                ):
                    ids.append(token)
                mx.synchronize(self._stream)
                _require(sampler_calls == count + 1, "Native lookahead changed")
            else:
                start = monotonic_ns()
                cursor = _Lookahead(steps, steps.feed(tail), mode == "pipelined")
                for index in range(count):
                    has_next = index + 1 < count
                    ids.append(cursor.read(has_next))
                    # Match the native allocator cache clearing cadence.
                    if index % 256 == 0:
                        mx.clear_cache()
                    if has_next:
                        cursor.advance()
                cursor.finish("fixed_decode", "length")
                accepted_key = steps.key()
            end = monotonic_ns()
            _require(start is not None and end > start, "Missing decode timing boundary")
            _require(len(ids) == count, f"{mode} did not return {count} IDs")
            _require(all(offset == len(prompt_ids) + count for offset in steps.offsets()),
                     f"{mode} fixed decode cache offset mismatch")
            return dict(
                mode=mode, seed=seed, accepted_ids=ids, cache_offsets=steps.offsets(),
                accepted_rng_key=steps.key_value(accepted_key),
                extra_draw_ids=[steps.read(token) for token in extra_draws],
                start_ns=start, end_ns=end, elapsed_decode_ns=end - start,
                output_tokens=count, tokens_per_second=count * 1e9 / (end - start),
            )

    def preflight(self, measure) -> dict:
        """Run unscored decoder checks and persist the raw comparison evidence."""
        natural = "What is 7 + 5?"
        forced = "What is 9 times 6?"
        seeds = (0xE001, 0xE002)
        modes = ("native", "synchronous", "pipelined")
        report = dict(
            status="running", warmups={}, controlled={}, fixed_warmups={}, comparison=[],
            timing_start="before the final prompt-token forward on all paths",
            timing_end="after decoder drain",
            native_extra_draws="generate_step queues draw 257 and drains it outside the accepted IDs",
        )
        try:
            for label, problem, seed, cap in (
                ("natural", natural, seeds[0], REASONING_CAP),
                ("forced", forced, seeds[1], 1),
            ):
                records = report["warmups"][label] = {}
                for mode in ("synchronous", "pipelined"):
                    events = []
                    row = records[mode] = dict(events=events)
                    row["result"] = self.run(
                        problem, seed, lambda kind, **fields: events.append(dict(kind=kind, **fields)),
                        lambda: False, pipelined=mode == "pipelined", reasoning_cap=cap,
                    )
                    _check_result(row["result"], events, label)
                _check_pair(records, label)

            self._controlled_checks(report["controlled"], natural)
            fixed_prompt = "What is the sum of the integers from 1 through 20?"
            _, _, ids = self.prompt(fixed_prompt)
            report["fixed_prompt"] = dict(problem=fixed_prompt, prompt_ids=ids)
            for mode in modes:
                report["fixed_warmups"][mode] = self._fixed_decode(ids, 0xE100, mode)
            _check_fixed_ids(report["fixed_warmups"].values())

            for index in range(3):
                seed = 0xE101 + index
                order = modes[index:] + modes[:index]
                rows = []
                report["comparison"].append(dict(round=index + 1, order=list(order), rows=rows))
                for mode in order:
                    row = self._fixed_decode(ids, seed, mode)
                    rows.append(row)
                    reading = measure(row["start_ns"], row["end_ns"])
                    row["measurement"] = reading
                    gross, watts = reading["gross_j"], reading["mean_w"]
                    _require(reading.get("valid", True) and
                             math.isfinite(gross) and gross > 0 and math.isfinite(watts) and watts > 0,
                             f"Invalid energy measurement for {mode} round {index + 1}: {reading}")
                    row.update(gross_j=gross, mean_w=watts,
                               gross_j_per_output_token=gross / row["output_tokens"])
                _check_fixed_ids(rows)

            report["status"] = "passed"
            _write_debug(report)
            with DEBUG_PATH.open(encoding="utf-8") as file:
                _require(json.load(file) == report, "Preflight evidence failed the persistence check")
            return report
        except Exception as exc:
            report.update(status="failed", error_type=type(exc).__name__, error=str(exc))
            _write_debug(report)
            raise

    def _controlled_checks(self, report, problem):
        digit = self._encode("2")
        _require(len(digit) == 1, "Expected a single-token digit for controlled checks")
        ordinary = digit[0]
        cases = {
            "last_draw_close": ([ordinary] * (REASONING_CAP - 1) + [CLOSE, ordinary, 151645],
                                REASONING_CAP, 2, "natural", "eos", None, 0),
            "last_draw_body": ([ordinary] * REASONING_CAP + [ordinary, 151645],
                               REASONING_CAP, 2, "forced", "eos", None, 0),
            "early_eos": ([151643, ordinary], 2, 2, "early_eos", "early_eos", None, 1),
            "answer_cap": ([CLOSE, OPEN, CLOSE], 2, 2, "natural", "answer_cap", None, 1),
            "stop_before_first_draw": ([], 3, 2, "interrupted", "interrupted", 1, 0),
            "token_stop": ([ordinary, ordinary], 3, 2, "interrupted", "interrupted", 2, 1),
            "force_pending_stop": ([ordinary], 1, 2, "interrupted", "interrupted", 3, 0),
            "force_applied_stop": ([ordinary], 1, 2, "interrupted", "interrupted", 4, 0),
        }
        for name, (ids, think_cap, ans_cap, transition, finish, stop_at, discards) in cases.items():
            records = report[name] = {}
            for mode in ("synchronous", "pipelined"):
                events = []
                row = records[mode] = dict(events=events)
                checks = 0
                steps = _ScriptedSteps(ids)
                # Keep periodic checkpoints from the result and store full snapshots
                # only at transitions to keep this diagnostic compact.
                def emit(kind, **fields):
                    if kind == "checkpoint":
                        _require(all(isinstance(fields[key], list) for key in
                                     ("reasoning_ids", "answer_ids")),
                                 f"{name}: checkpoint omitted partial IDs")
                    else:
                        events.append(dict(kind=kind, **fields))

                def abort():
                    nonlocal checks
                    checks += 1
                    return checks == stop_at

                row["result"] = result = self._request(
                    problem, 0xE200, emit, abort, mode == "pipelined", think_cap, ans_cap,
                    lambda: steps,
                )
                _check_result(result, events, transition)
                _require(result["finish_reason"] == finish, f"{name}: unexpected finish")
                _require(len(result["discarded_draws"]) == (discards if mode == "pipelined" else 0),
                         f"{name}: wrong lookahead discard count")
                _require(result["sampled_ids"] == ids[:result["sampled_count"]],
                         f"{name}: unexpected accepted IDs")
                expected_kv = result["prompt_ids"] + result["sampled_ids"]
                for injection in result["injections"]:
                    offset = injection["token_offset"]
                    expected_kv[offset:offset] = injection["ids"]
                _require(steps.tokens == expected_kv, f"{name}: incorrect tokens committed to KV")
                _require(result["rng_key"] == result["sampled_count"], f"{name}: RNG was not restored")
                event_counts = Counter(event["kind"] for event in events)
                _require(event_counts["force_requested"] ==
                         int(transition == "forced" or name.startswith("force_")),
                         f"{name}: wrong number of force requests")
                _require(event_counts["force_applied"] ==
                         int(transition == "forced" or name == "force_applied_stop"),
                         f"{name}: wrong number of force applications")
                _require(event_counts["force_aborted"] == int(name == "force_pending_stop"),
                         f"{name}: wrong number of force aborts")
                if name.startswith("last_draw_"):
                    _require(len(result["reasoning_ids"]) == REASONING_CAP - int(name == "last_draw_close")
                             and len(result["checkpoints"]) == REASONING_CAP // CHECKPOINT_INTERVAL,
                             f"{name}: incorrect body count or checkpoints")
            _check_pair(records, name)


class _ScriptedSteps:
    """Model-free backend for exercising the production phase and event logic."""

    def __init__(self, ids):
        self.ids = ids
        self.position = 0
        self.tokens = []

    def offsets(self):
        return [len(self.tokens)]

    def feed(self, tokens):
        self.tokens.extend(tokens if isinstance(tokens, list) else [tokens])

    prefill = feed

    def draw(self, _logits):
        # A speculative draw can cross a scripted phase boundary or EOS. Its
        # position is restored on drain and the ID stays out of the transcript.
        token = self.ids[self.position] if self.position < len(self.ids) else OPEN
        self.position += 1
        return token

    def queue(self, _token):
        pass

    def sync(self, *_values):
        pass

    def validate_cache_dtype(self):
        pass

    @staticmethod
    def read(token):
        return token

    def key(self):
        return self.position

    @staticmethod
    def key_value(key):
        return key

    def restore(self, key):
        self.position = key

    @staticmethod
    def peak_memory():
        return None


def _check_result(result, events, transition):
    _require(result["transition"] == transition,
             f"Expected {transition}, observed {result['transition']}")
    counts = Counter(event["kind"] for event in events)
    _require(counts["force_applied"] == int(result["forced"]), "Force application count mismatch")
    _require(counts["force_applied"] <= counts["force_requested"] <= 1, "Force request count mismatch")
    if counts["force_applied"]:
        requested = next(event for event in events if event["kind"] == "force_requested")
        applied = next(event for event in events if event["kind"] == "force_applied")
        _require(requested["force_id"] == applied["force_id"] == result["force_id"],
                 "Force event IDs do not reconcile")
        _require(requested["token_offset"] == applied["token_offset"], "Force insertion offset changed")
    if transition in ("natural", "forced"):
        _require(counts["answer_prefill"] == 1, "Missing shared answer prefill")
    expected_context = len(result["prompt_ids"]) + result["sampled_count"] + result["injected_count"]
    _require(expected_context == result["context_length"], "Context accounting mismatch")
    _require(all(offset == expected_context for offset in result["cache_offsets"]),
             "Final cache offset mismatch")
    _require(len(result["sampled_phases"]) == result["sampled_count"], "Sample phase count mismatch")
    _require(result["sampled_count"] == result["completion_text_tokens"] +
             result["natural_delimiter_count"] + result["eos_count"], "Sample accounting mismatch")
    terminal_event = "interrupted_attempt" if result["partial"] else "completion"
    _require(counts[terminal_event] == 1 and events[-1]["kind"] == terminal_event,
             "Missing terminal event")
    _require(all(event["reasoning_ids"] == result["reasoning_ids"][:len(event["reasoning_ids"])]
                 and event["answer_ids"] == result["answer_ids"][:len(event["answer_ids"])]
                 for event in events), "Event IDs disagree with the accepted prefixes")


def _check_pair(records, label):
    sync = records["synchronous"]["result"]
    pipe = records["pipelined"]["result"]
    fields = ("sampled_ids", "sampled_phases", "reasoning_ids", "answer_ids", "rng_key",
              "cache_offsets", "cache_boundaries", "transition", "finish_reason")
    for field in fields:
        _require(sync[field] == pipe[field], f"{label}: custom decoding differs in {field}")
    _require(not sync["discarded_draws"], f"{label}: synchronous decoder discarded a draw")
    expected_discards = []
    for phase, limit in (("reasoning", pipe["reasoning_cap"]), ("answer", pipe["answer_cap"])):
        phase_draws = pipe["sampled_phases"].count(phase)
        if 0 < phase_draws < limit:
            expected_discards.append(phase)
    _require([draw["phase"] for draw in pipe["discarded_draws"]] == expected_discards,
             f"{label}: unexpected lookahead discards")
    for draw in pipe["discarded_draws"]:
        boundary = next(row for row in sync["cache_boundaries"] if row["label"] == draw["cause"])
        _require(draw["restored_rng_key"] == boundary["rng_key"] and
                 draw["cache_offsets"] == boundary["cache_offsets"],
                 f"{label}: discarded draw changed RNG state or cache offset")


def _check_fixed_ids(rows):
    reference, *others = rows
    for row in others:
        if reference["accepted_ids"] != row["accepted_ids"]:
            first = next(index for index, (left, right) in
                         enumerate(zip(reference["accepted_ids"], row["accepted_ids"]))
                         if left != right)
            raise RuntimeError(f"Fixed decode {reference['mode']} vs {row['mode']} "
                               f"diverged at draw {first + 1}, seed {row['seed']}")
        _require(reference["accepted_rng_key"] == row["accepted_rng_key"],
                 f"Fixed decode RNG mismatch for {row['mode']}, seed {row['seed']}")
