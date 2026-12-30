"""Offline exports and grading for the budgeted MATH-500 baseline."""

import csv
import hashlib
import json
import math
import re
import threading
from collections import Counter, defaultdict
from dataclasses import asdict, dataclass, replace
from importlib.metadata import version
from itertools import count
from pathlib import Path
from urllib.parse import quote

import numpy as np
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.figure import Figure
from math_verify import LatexExtractionConfig, parse, verify
from math_verify.errors import TimeoutException

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / ".work" / "math500" / "test.jsonl"
TRIAL_KEY = ("run_id", "session_id", "unique_id", "replicate", "attempt")
TRANSITIONS = ("natural", "forced", "early_eos")
OUTCOMES = ("correct", "incorrect", "missing", "invalid")
THERMAL_STATES = ("nominal", "fair", "serious", "critical")
ANSWER_PREFILL = "\n\nThe final answer is \\boxed{"
SCORING_VERSION = "math500-mlx-v1"
MATH_VERIFY_VERSION = "0.9.0"
LATEX = LatexExtractionConfig(boxed_match_priority=-1)
LATEX = replace(LATEX, normalization_config=replace(LATEX.normalization_config, units=False))
PARSE_OPTIONS = {
    "extraction_mode": "first_match",
    "fallback_mode": "no_fallback",
    "parsing_timeout": 5,
    "raise_on_error": True,
}
VERIFY_OPTIONS = {
    "strict": True,
    "float_rounding": 6,
    "numeric_precision": 15,
    "allow_set_relation_comp": False,
    "timeout_seconds": 5,
    "raise_on_error": True,
}
LATEX_TOKEN = re.compile(r"\\[a-zA-Z]+|\\[\s\S]|[{}]")
DRIFT_FIELDS = {
    "tokens_s": "Decode tokens/s",
    "j_per_token": "Gross J / decode token",
    "gpu_w": "GPU power (W)",
    "gpu_mhz": "GPU frequency (MHz)",
    "gpu_util_pct": "GPU utilization (%)",
}


def _read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl(path, *, optional=False):
    if optional and not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n")
            if line.strip()]


def _json_safe(value):
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, dict):
        return {key: _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    return value


def _json(value, **kwargs):
    return json.dumps(_json_safe(value), ensure_ascii=False, allow_nan=False, **kwargs)


def _write_jsonl(path, rows):
    with path.open("w", encoding="utf-8") as file:
        for row in rows:
            file.write(_json(row) + "\n")


def _write_csv(path, rows, fields):
    fields = list(dict.fromkeys([*fields, *(key for row in rows for key in row)]))
    with path.open("w", encoding="utf-8", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: _json(value) if isinstance(value, (list, dict, tuple))
                             else _json_safe(value) for key, value in row.items()})


def _trial_key(trial):
    return {name: trial[name] for name in TRIAL_KEY}


def _ratio(numerator, denominator):
    return numerator / denominator if numerator is not None and denominator else None


def _finite(value, *, nonnegative=False):
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    if not math.isfinite(value) or (nonnegative and value < 0):
        return None
    return value


def _complete_sum(values):
    return sum(values) if all(value is not None for value in values) else None


def _boxes(response):
    """Return top-level box candidates in source order, including broken boxes."""
    candidates = []
    depth = 0
    content_start = None
    for match in LATEX_TOKEN.finditer(response):
        token = match[0]
        if token == r"\boxed" and depth == 0:
            argument = re.match(r"\s*\{", response[match.end():])
            candidate = {"offset": match.start(), "raw": None, "status": "malformed_box"}
            candidates.append(candidate)
            if argument:
                content_start = match.end() + argument.end()
                candidate["status"] = "unclosed_box"
        elif token == "{":
            depth += 1
        elif token == "}" and depth:
            depth -= 1
            if depth == 0 and content_start is not None:
                raw = response[content_start:match.start()]
                candidates[-1].update(raw=raw, status="valid_box" if raw.strip() else "empty_box")
                content_start = None
    if content_start is not None:
        candidates[-1]["raw"] = response[content_start:]
    return candidates


def _math_span(expression):
    # Remove one enclosing delimiter before putting the whole answer in display math.
    for left, right in ((r"\[", r"\]"), (r"\(", r"\)"), ("$$", "$$"), ("$", "$")):
        if expression.startswith(left) and expression.endswith(right):
            if len(expression) >= len(left) + len(right):
                expression = expression[len(left):-len(right)]
                break
    return rf"\[{expression}\]"


def _parsed_records(expressions):
    return [{"form": str(value), "type": type(value).__name__} for value in expressions]


def _grade(trial, reference, completed):
    candidates = _boxes(trial["response"])
    last = candidates[-1] if candidates else {"raw": None, "status": "unboxed"}
    raw = last["raw"]
    answer = raw.strip() if raw is not None else None
    gold = reference["answer"] if reference is not None else None
    grade = {
        **_trial_key(trial), "position": trial["position"],
        "scoring_version": SCORING_VERSION,
        "reference": gold, "reference_solution": reference["solution"] if reference else None,
        "extracted_raw": raw, "extracted_normalized": answer,
        "box_count": len(candidates), "box_candidates": candidates,
        "multiple_boxes": len(candidates) > 1,
        "conflicting_boxes": len({box["raw"].strip() for box in candidates
                                  if box["status"] == "valid_box"}) > 1,
        "format_compliant": last["status"] == "valid_box",
        "gold_parsed": None, "answer_parsed": None,
        "exact": None, "symbolic": None, "correct": None, "outcome": None,
        "status": "interrupted", "grader_failure": None, "audit_reasons": [],
    }
    if not completed:
        grade["audit_status"] = "not_scored"
        return grade

    grade.update(exact=False, symbolic=False, correct=False, outcome="invalid")
    if trial["transition"] == "early_eos" or trial["finish_reason"] == "early_eos":
        grade.update(status="early_eos", outcome="missing", format_compliant=False)
    elif not candidates:
        grade.update(status="unboxed", outcome="missing")
    elif not grade["format_compliant"]:
        grade["status"] = last["status"]
    elif gold is None:
        grade.update(status="missing_gold", grader_failure="missing_gold")
    elif answer == gold.strip():
        grade.update(status="exact_match", exact=True, correct=True, outcome="correct")
    else:
        stage = "gold_parse"
        try:
            gold_parsed = parse(_math_span(gold.strip()), (LATEX,), **PARSE_OPTIONS)
            grade["gold_parsed"] = _parsed_records(gold_parsed)
            stage = "answer_parse"
            answer_parsed = parse(_math_span(answer), (LATEX,), **PARSE_OPTIONS)
            grade["answer_parsed"] = _parsed_records(answer_parsed)
            if not gold_parsed:
                grade.update(status="unparsed_gold", grader_failure="unparsed_gold")
            elif not answer_parsed:
                grade["status"] = "unparsed_answer"
            else:
                stage = "verify"
                match = bool(verify(gold_parsed, answer_parsed, **VERIFY_OPTIONS))
                grade.update(symbolic=match, correct=match,
                             status="symbolic_match" if match else "verified_mismatch",
                             outcome="correct" if match else "incorrect")
        except (TimeoutException, Exception) as error:
            timeout = isinstance(error, TimeoutException)
            failure = f"{stage}_{'timeout' if timeout else 'error'}"
            grade.update(status=failure, grader_failure=failure,
                         exception={"type": type(error).__name__, "message": str(error)})

    reasons = grade["audit_reasons"]
    if grade["multiple_boxes"]:
        reasons.append("multiple_boxes")
    if not candidates:
        reasons.append("unboxed")
    if grade["grader_failure"]:
        reasons.append(grade["grader_failure"])
    if grade["gold_parsed"] == [] and "unparsed_gold" not in reasons:
        reasons.append("unparsed_gold")
    grade["audit_status"] = "pending" if reasons else "not_flagged"
    return grade


def _exact_loop(ids):
    tokens = np.asarray(ids)
    earliest = None
    longest = None
    for period in range(1, min(32, len(tokens) - 1) + 1):
        equal = tokens[period:] == tokens[:-period]
        boundaries = np.flatnonzero(np.diff(equal, prepend=False, append=False))
        starts, stops = boundaries[::2], boundaries[1::2]
        eligible = stops - starts + period >= 128
        for start, stop in zip(starts[eligible], stops[eligible]):
            span = ((int(stop - start) + period) // period) * period
            if span < 128:
                continue
            start = int(start)
            if earliest is None or (start, period) < earliest:
                earliest = (start, period)
            candidate = (-span, start, period)
            if longest is None or candidate < longest:
                longest = candidate
    if earliest is None:
        return None
    return {"first_index_zero_based": earliest[0], "period": earliest[1],
            "longest_span": -longest[0], "longest_start_index_zero_based": longest[1],
            "longest_period": longest[2]}


def _thermal_state(value):
    if type(value) is int and 0 <= value < len(THERMAL_STATES):
        return THERMAL_STATES[value]
    return str(value).lower() if value is not None else None


@dataclass
class Attempt:
    raw: dict
    path: Path
    grade: dict
    record: str
    loop: dict | None

    @property
    def completed(self):
        return self.grade["outcome"] is not None

    @property
    def energy(self):
        measurement = self.raw["measurements"]
        return (_finite(measurement.get("gross_j"), nonnegative=True)
                if measurement.get("valid") is True else None)

    @property
    def thermal_flag(self):
        measurement = self.raw["measurements"]
        states = {measurement.get(key) for key in ("thermal_start", "thermal_end", "thermal_max")}
        states.update(key for key, duration in (measurement.get("thermal_seconds") or {}).items()
                      if _finite(duration, nonnegative=True))
        return bool({_thermal_state(state) for state in states} & {"serious", "critical"})


def _load_attempts(run, sessions, references):
    paths = sorted(run.glob("sessions/*/trials/*.json"))
    trials = [(path, _read_json(path)) for path in paths]
    trials.sort(key=lambda item: (item[1]["position"], item[1]["replicate"], item[1]["attempt"],
                                  item[1]["start_ns"] or 0, item[0]))
    attempts = []
    for number, (path, trial) in enumerate(trials, 1):
        completed = (not trial["partial"] and trial["transition"] != "interrupted"
                     and trial["finish_reason"] in {"eos", "early_eos", "answer_cap"})
        reference = references.get(trial["unique_id"])
        grade = _grade(trial, reference, completed)
        grade["trial_path"] = path.relative_to(run).as_posix()
        events = sessions[path.parent.parent.name]["thermal_changes"]
        start, end = trial["start_ns"], trial["end_ns"]
        grade["thermal_event_flag"] = any(
            start is not None and end is not None and start <= event["time_ns"] < end
            and _thermal_state(event["new"]) in {"serious", "critical"}
            for event in events
        )
        attempts.append(Attempt(trial, path, grade, f"records/{number:04d}.md",
                                _exact_loop(trial["reasoning_ids"])))
    return attempts


def _write_record(out, attempt):
    trial, grade = attempt.raw, attempt.grade
    if trial["response"].startswith(ANSWER_PREFILL):
        prefill = ANSWER_PREFILL
        body = trial["response"][len(prefill):]
    else:
        prefill = ""
        body = trial["response"]
    sections = [
        ("Original question", trial["question"]),
        ("Sampled reasoning", trial["reasoning"]),
        ("Reasoning closure", "</think>" if trial["forced"] or trial["transition"] == "natural"
         else ""),
        ("Shared answer prefill", prefill),
        ("Sampled answer continuation", body),
        ("Reference answer", grade["reference"]),
        ("Reference solution", grade["reference_solution"]),
    ]
    lines = [
        f"# {trial['unique_id']}", "",
        f"Position {trial['position']} · Session {trial['session_id']} · Attempt {trial['attempt']}",
        "",
        f"Transition **{trial['transition']}** · Finish **{trial['finish_reason']}** · "
        f"Grade **{grade['status']}**",
        "",
        f"Reasoning tokens {len(trial['reasoning_ids'])} · Answer body tokens {len(trial['answer_ids'])}"
        f" · Elapsed {_fmt(trial['elapsed_s'])} s · Gross energy {_fmt(attempt.energy)} J",
        "",
        f"[Raw trial](../../{quote(grade['trial_path'])})",
    ]
    for heading, content in sections:
        if heading == "Reasoning closure":
            heading += " (injected)" if trial["forced"] else " (sampled when present)"
        content = "" if content is None else content
        # A longer fence preserves model text containing Markdown fences.
        fence = "\x60" * max(3, 1 + max(map(len, re.findall(r"\x60+", content)), default=0))
        lines.extend(["", f"## {heading}", "", fence, content, fence])
    (out / attempt.record).write_text("\n".join(lines) + "\n", encoding="utf-8")


def _wilson(successes, n):
    if n == 0:
        return None
    z = 1.959963984540054
    p = successes / n
    denominator = 1 + z * z / n
    midpoint = (p + z * z / (2 * n)) / denominator
    half_width = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    return [max(0.0, midpoint - half_width), min(1.0, midpoint + half_width)]


def _bootstrap(attempts):
    result = {
        "seed": 4242, "resamples": 10_000, "percentiles": [2.5, 97.5],
        "mean_j_per_request": None, "accuracy_per_joule": None,
        "accuracy_per_joule_defined_resamples": 0, "unavailable_reason": None,
    }
    if not attempts:
        result["unavailable_reason"] = "empty_prefix"
        return result
    if any(item.energy is None for item in attempts):
        result["unavailable_reason"] = "incomplete_energy_coverage"
        return result
    if len({item.raw["unique_id"] for item in attempts}) != len(attempts):
        result["unavailable_reason"] = "multiple_completed_trials_per_question"
        return result

    energies = np.asarray([item.energy for item in attempts], dtype=float)
    correct = np.asarray([item.grade["correct"] for item in attempts])
    rng = np.random.default_rng(result["seed"])
    totals, efficiencies = [], []
    for start in range(0, result["resamples"], 500):
        size = min(500, result["resamples"] - start)
        indexes = rng.integers(len(attempts), size=(size, len(attempts)))
        joules = energies[indexes].sum(axis=1)
        totals.extend(joules)
        positive = joules > 0
        efficiencies.extend(correct[indexes[positive]].sum(axis=1) / joules[positive])
    result["mean_j_per_request"] = np.percentile(
        np.asarray(totals) / len(attempts), result["percentiles"], method="linear").tolist()
    result["accuracy_per_joule_defined_resamples"] = len(efficiencies)
    if len(efficiencies) == result["resamples"]:
        result["accuracy_per_joule"] = np.percentile(
            efficiencies, result["percentiles"], method="linear").tolist()
    else:
        result["unavailable_reason"] = "nonpositive_energy_in_resamples"
    return result


def _distribution(values):
    observed = np.asarray([value for value in values if value is not None], dtype=float)
    n = len(observed)
    stats = dict.fromkeys(("total", "mean", "median", "p90", "p95", "max", "top_10pct_share"))
    stats.update(n=n, missing=len(values) - n, top_10pct_count=math.ceil(n / 10))
    if n:
        total = float(observed.sum())
        median, p90, p95 = np.percentile(observed, [50, 90, 95], method="linear").tolist()
        top = float(np.sort(observed)[-stats["top_10pct_count"]:].sum())
        stats.update(total=total, mean=total / n, median=median, p90=p90, p95=p95,
                     max=float(observed.max()), top_10pct_share=_ratio(top, total))
    return stats


def _metrics(attempts):
    n = len(attempts)
    correct = sum(item.grade["correct"] for item in attempts)
    forced = sum(item.raw["transition"] == "forced" for item in attempts)
    valid_answers = sum(item.grade["format_compliant"] for item in attempts)
    answer_caps = sum(item.raw["finish_reason"] == "answer_cap" for item in attempts)
    energies = [item.energy for item in attempts]
    measured = [energy for energy in energies if energy is not None]
    gross = _complete_sum(energies)
    return {
        "n": n, "correct": correct, "forced": forced, "accuracy": _ratio(correct, n),
        "forced_rate": _ratio(forced, n), "gross_j": gross, "observed_gross_j": sum(measured),
        "energy_n": len(measured), "mean_j_per_request": _ratio(gross, n),
        "accuracy_per_joule": _ratio(correct, gross),
        "joules_per_correct": _ratio(gross, correct),
        "valid_answers": valid_answers, "valid_answer_rate": _ratio(valid_answers, n),
        "answer_caps": answer_caps, "answer_cap_rate": _ratio(answer_caps, n),
    }


def _load_sessions(run):
    sessions = {}
    for folder in sorted((run / "sessions").glob("*")):
        if not folder.is_dir():
            continue
        metadata_path = folder / "session.json"
        metadata = _read_json(metadata_path) if metadata_path.exists() else {}
        events = _read_jsonl(folder / "events.jsonl", optional=True)
        sessions[folder.name] = {
            "metadata": metadata,
            "metadata_present": metadata_path.exists(),
            "thermal_changes": sorted(
                (event for event in events if event.get("kind") == "thermal_change"),
                key=lambda event: event["time_ns"],
            ),
            "interventions": _read_jsonl(folder / "interventions.jsonl", optional=True),
        }
    return sessions


def _forced_rows(sessions, attempts, references):
    by_position = defaultdict(list)
    for item in attempts:
        by_position[item.path.parent.parent.name, item.raw["position"], item.raw["attempt"]].append(item)
    applied = Counter()
    issues = []
    rows = []
    for session_id, session in sessions.items():
        events_by_id = defaultdict(list)
        for event in session["interventions"]:
            events_by_id[event["force_id"]].append(event)
        for force_id, events in events_by_id.items():
            events.sort(key=lambda event: event["time_ns"])
            position, attempt_id = events[0]["position"], events[0]["attempt"]
            candidates = by_position[session_id, position, attempt_id]
            match = candidates[0] if len(candidates) == 1 else None
            trial = match.raw if match else {}
            grade = match.grade if match else {}
            kinds = Counter(event["kind"] for event in events)
            request = next((event for event in events if event["kind"] == "force_requested"), {})
            application = next((event for event in events if event["kind"] == "force_applied"), {})
            aborted = kinds["force_aborted"] > 0
            status = ("applied" if application else "aborted" if aborted
                      else "pending" if request else "unknown")
            if application and match:
                applied[match.path] += kinds["force_applied"]
            same_attempt = all((event["position"], event["attempt"]) == (position, attempt_id)
                               for event in events)
            if (match is None or not same_attempt or kinds["force_requested"] != 1
                    or kinds["force_applied"] > 1 or (application and aborted)
                    or (request and application and application["time_ns"] < request["time_ns"])):
                issues.append({"session_id": session_id, "force_id": force_id,
                               "matched_trials": len(candidates), "event_kinds": dict(kinds),
                               "consistent_attempt": same_attempt})
            unique_id = trial.get("unique_id", events[0].get("unique_id"))
            reference = references.get(unique_id, {})
            detail = {**request, **application}
            rows.append({
                "force_id": force_id, "session_id": session_id, "position": position,
                "attempt": attempt_id, "run_id": trial.get("run_id", events[0].get("run_id")),
                "unique_id": unique_id, "replicate": trial.get("replicate", events[0].get("replicate")),
                "level": trial.get("level", reference.get("level")),
                "subject": trial.get("subject", reference.get("subject")),
                "seed": trial.get("seed", events[0].get("seed")), "status": status,
                "requested_ns": request.get("time_ns"), "applied_ns": application.get("time_ns"),
                "transition_elapsed_s": ((application["time_ns"] - request["time_ns"]) / 1e9
                                         if application and request else None),
                "insertion_token_offset": detail.get("token_offset", detail.get("insertion_token_offset")),
                "insertion_byte_offset": detail.get("byte_offset", detail.get("insertion_byte_offset")),
                "reasoning_tokens": len(trial["reasoning_ids"]) if match else None,
                "answer_tokens": len(trial["answer_ids"]) if match else None,
                "finish_reason": trial.get("finish_reason"), "completed": match.completed if match else None,
                "extracted_answer": grade.get("extracted_normalized"),
                "reference": grade.get("reference", reference.get("answer")), "grade": grade.get("status"),
                "correct": grade.get("correct"), "elapsed_s": trial.get("elapsed_s"),
                "gross_j": match.energy if match else None, "record": match.record if match else None,
                "trial_path": grade.get("trial_path"), "event_count": len(events), "events": events,
            })
    for item in attempts:
        if applied[item.path] != int(bool(item.raw["forced"])):
            issues.append({
                "trial": item.grade["trial_path"], "forced_flag": item.raw["forced"],
                "applied_events": applied[item.path],
            })
    rows.sort(key=lambda row: (row["position"], row["attempt"], row["session_id"], str(row["force_id"])))
    return rows, issues


def _thermal_exports(sessions, attempts):
    points, changes, session_summary = [], [], []
    excluded = Counter()
    by_session = defaultdict(list)
    for item in attempts:
        session_id = item.path.parent.parent.name
        by_session[session_id].append(item)
        for interval in item.raw["intervals"]:
            if (interval.get("phase") not in {"reasoning", "thinking", "answer"}
                    or interval.get("crosses_phase_boundary")
                    or interval.get("phase_boundary")
                    or interval.get("start_phase", interval["phase"])
                    != interval.get("end_phase", interval["phase"])):
                excluded["phase_boundary_or_unknown_phase"] += 1
                continue
            if interval.get("tokens", interval.get("token_count", 128)) != 128:
                excluded["non_128_token_interval"] += 1
                continue
            context = _finite(interval.get("context_length"), nonnegative=True)
            elapsed = _finite(interval.get("elapsed_session_s"), nonnegative=True)
            start, end = interval.get("start_ns"), interval.get("end_ns")
            trial_start, trial_end = item.raw["start_ns"], item.raw["end_ns"]
            if (context is None or elapsed is None or start is None or end is None or start >= end
                    or (trial_start is not None and start < trial_start)
                    or (trial_end is not None and end > trial_end)):
                excluded["invalid_interval_bounds_or_context"] += 1
                continue
            phase = "reasoning" if interval["phase"] == "thinking" else interval["phase"]
            points.append({
                **_trial_key(item.raw), "position": item.raw["position"],
                "phase": phase, "context_length": context,
                "context_band_start": int(context // 1024) * 1024,
                "start_ns": start, "end_ns": end, "elapsed_session_s": elapsed,
                **{field: _finite(interval.get(field), nonnegative=True) for field in DRIFT_FIELDS},
                "partial": not item.completed,
            })

    for session_id, session in sessions.items():
        metadata = session["metadata"]
        items = by_session[session_id]
        start = metadata.get("start_ns")
        elapsed = _finite(metadata.get("elapsed_s"), nonnegative=True)
        session_j = _finite(metadata.get("session_j"), nonnegative=True)
        stop = metadata.get("stop")
        stop_details = stop if isinstance(stop, dict) else {}
        end = metadata.get("end_ns", stop_details.get("end_ns", stop_details.get("stop_ns")))
        if end is None and start is not None and elapsed is not None:
            end = start + round(elapsed * 1e9)
        session_events = session["thermal_changes"]
        initial_state = metadata.get("thermal_start")
        if initial_state is None and session_events:
            initial_state = session_events[0]["old"]
        session_seconds = Counter()
        state = _thermal_state(initial_state)
        cursor = start
        for event in session_events:
            timestamp = event["time_ns"]
            changes.append({
                **event, "session_id": session_id,
                "elapsed_session_s": (timestamp - start) / 1e9 if start is not None else None,
            })
            if cursor is None or timestamp < cursor:
                state = _thermal_state(event["new"])
                continue
            if end is not None and timestamp > end:
                continue
            session_seconds[state or "unknown"] += (timestamp - cursor) / 1e9
            cursor, state = timestamp, _thermal_state(event["new"])
        if cursor is not None and end is not None and end >= cursor:
            session_seconds[state or "unknown"] += (end - cursor) / 1e9

        trial_seconds = Counter()
        thermal_coverage = 0
        for item in items:
            times = item.raw["measurements"].get("thermal_seconds") or {}
            valid_times = {key: value for key, value in times.items()
                           if _finite(value, nonnegative=True) is not None}
            thermal_coverage += bool(valid_times)
            for key, seconds in valid_times.items():
                trial_seconds[_thermal_state(key)] += seconds
        completed = [item for item in items if item.completed]
        partial = [item for item in items if not item.completed]
        attempted_energy = _complete_sum([item.energy for item in items])
        attempted_s = _complete_sum([_finite(item.raw["elapsed_s"], nonnegative=True) for item in items])
        session_summary.append({
            "session_id": session_id, "metadata_present": session["metadata_present"],
            "start_ns": start, "end_ns": end, "start_utc": metadata.get("start_utc"),
            "stop_utc": metadata.get("stop_utc", stop_details.get("stop_utc")),
            "stop": stop, "elapsed_s": elapsed, "session_j": session_j, "fault": metadata.get("fault"),
            "count_at_stop_request": stop_details.get("count_at_request",
                stop_details.get("completed_at_request", stop_details.get(
                    "count_at_stop_request", metadata.get("count_at_stop_request")))),
            "completed": len(completed), "interrupted": len(partial),
            "completed_gross_j": _complete_sum([item.energy for item in completed]),
            "interrupted_gross_j": _complete_sum([item.energy for item in partial]),
            "outside_attempt_gross_j": (session_j - attempted_energy
                                        if None not in (session_j, attempted_energy) else None),
            "outside_attempt_s": (elapsed - attempted_s
                                  if None not in (elapsed, attempted_s) else None),
            "session_thermal_seconds": dict(session_seconds),
            "trial_thermal_seconds": dict(trial_seconds), "trials_with_thermal_times": thermal_coverage,
            "thermal_change_count": len(session_events),
        })
    return points, changes, session_summary, dict(excluded)


def _save_figure(figure, path):
    FigureCanvasAgg(figure).print_png(path)
    figure.clear()


def _plots(out, attempts, groups, points, changes):
    figure = Figure(figsize=(10, 4), layout="constrained")
    for axis, field, title in zip(figure.subplots(1, 2), ("reasoning_ids", "answer_ids"),
                                  ("Reasoning tokens", "Answer body tokens")):
        values = [[len(item.raw[field]) for item in attempts if item.raw["transition"] == transition]
                  for transition in TRANSITIONS]
        if attempts:
            bins = np.histogram_bin_edges([length for group in values for length in group], bins=30)
            populated = [(transition, group) for transition, group in zip(TRANSITIONS, values) if group]
            for transition, group in populated:
                axis.hist(group, bins=bins, histtype="step", linewidth=1.8,
                          label=f"{transition} (n={len(group)})")
            axis.legend()
        axis.set(xlabel=title, ylabel="Completed attempts")
    _save_figure(figure, out / "lengths.png")

    figure = Figure(figsize=(12, 8), layout="constrained")
    for axis, (field, metrics) in zip(figure.subplots(2, 2).flat, groups.items()):
        for label, row in metrics.items():
            if row["n"] and row["gross_j"] is not None:
                axis.scatter(row["gross_j"], row["accuracy"], label=f"{label} (n={row['n']})")
        if axis.collections:
            axis.legend(fontsize=8)
        else:
            axis.text(0.5, 0.5, "No groups with complete energy", transform=axis.transAxes, ha="center")
        axis.set(title=field, xlabel="Total gross energy (J)", ylabel="Accuracy", ylim=(-0.04, 1.04))
    _save_figure(figure, out / "accuracy_vs_gross_joules.png")

    strata = defaultdict(list)
    for point in points:
        strata[point["session_id"], point["phase"], point["context_band_start"]].append(point)
    available_sessions = sorted({session for session, _, _ in strata})
    drift = []
    for session_number, session_id in enumerate(available_sessions, 1):
        keys = sorted(key for key in strata if key[0] == session_id)
        session_changes = [event for event in changes if event["session_id"] == session_id
                           and event["elapsed_session_s"] is not None and event["elapsed_session_s"] >= 0]
        for page_start in range(0, len(keys), 4):
            page = keys[page_start:page_start + 4]
            figure = Figure(figsize=(4.2 * len(page), 10), layout="constrained")
            figure.suptitle(f"{session_id} · Full 128-token intervals · Thermal changes shown as vertical lines")
            axes = figure.subplots(len(DRIFT_FIELDS), len(page), squeeze=False, sharex="col")
            filename = f"thermal_drift_{session_number:03d}_{page_start // 4 + 1:02d}.png"
            for column, key in enumerate(page):
                _, phase, band = key
                rows = strata[key]
                counts = {field: sum(row[field] is not None for row in rows) for field in DRIFT_FIELDS}
                drift.append({"session_id": session_id, "phase": phase, "context_band_start": band,
                              "intervals": len(rows), "metric_counts": counts, "plot": filename})
                axes[0, column].set_title(f"{phase}, context {band}–{band + 1023} (n={len(rows)})")
                for row_index, (field, label) in enumerate(DRIFT_FIELDS.items()):
                    axis = axes[row_index, column]
                    valid = [row for row in rows if row[field] is not None]
                    axis.scatter([row["elapsed_session_s"] / 60 for row in valid],
                                 [row[field] for row in valid], s=10, alpha=0.55)
                    axis.set_ylabel(label, fontsize=8)
                    axis.text(0.02, 0.96, f"n={len(valid)}", transform=axis.transAxes, va="top", fontsize=8)
                    for event in session_changes:
                        state = _thermal_state(event["new"])
                        axis.axvline(event["elapsed_session_s"] / 60, linestyle=":", linewidth=1,
                                     color={"fair": "goldenrod", "serious": "darkorange",
                                            "critical": "firebrick"}.get(state, "grey"))
                axes[-1, column].set_xlabel("Elapsed session time (min)")
            _save_figure(figure, out / filename)
    return drift


def _reconcile(attempts, completed, expected):
    trial_counts = Counter(tuple(_trial_key(item.raw).values()) for item in attempts)
    positions = Counter(item.raw["position"] for item in completed)
    actual_ids = [item.raw["unique_id"] for item in completed]
    prefix_issues = []
    for index, item in enumerate(completed, 1):
        expected_id = expected.get(index)
        if item.raw["position"] != index or item.raw["unique_id"] != expected_id:
            prefix_issues.append({"trial_path": item.grade["trial_path"], "expected_position": index,
                                  "expected_unique_id": expected_id})
    missing_power = [item.grade["trial_path"] for item in completed if item.energy is None]
    duplicate_keys = [list(key) for key, n in trial_counts.items() if n > 1]
    folder_mismatch = [item.grade["trial_path"] for item in attempts
                       if item.path.parent.parent.name != item.raw["session_id"]]
    missing_gold = [item.grade["trial_path"] for item in completed if item.grade["reference"] is None]
    transitions = Counter(item.raw["transition"] for item in completed)
    n_transition = sum(transitions[name] for name in TRANSITIONS)
    duplicate_positions = sorted(position for position, n in positions.items() if n > 1)
    duplicate_ids = sorted(unique_id for unique_id, n in Counter(actual_ids).items() if n > 1)
    prefix_valid = not prefix_issues and not duplicate_ids
    next_position = next((position for position in expected if position not in positions), None)
    return {
        "completion_rows": len(completed), "measurement_rows": len(completed),
        "grade_rows": len(completed), "matched_unique_trial_keys": not duplicate_keys and not folder_mismatch,
        "duplicate_trial_keys": duplicate_keys, "duplicate_completed_positions": duplicate_positions,
        "duplicate_completed_ids": duplicate_ids, "session_folder_mismatches": folder_mismatch,
        "missing_or_invalid_energy": missing_power, "missing_gold": missing_gold,
        "completed_ids": actual_ids, "ordered_prefix_valid": prefix_valid,
        "ordered_prefix_issues": prefix_issues,
        "completed_prefix_sha256": (hashlib.sha256(
            "".join(f"{unique_id}\n" for unique_id in actual_ids).encode("utf-8")).hexdigest()
            if prefix_valid else None),
        "prefix_hash_encoding": "UTF-8, one unique_id per line, LF including after the last ID",
        "last_completed_position": max(positions, default=None),
        "first_uncompleted_id": expected.get(next_position),
        "transition_total": n_transition, "transitions_reconcile": n_transition == len(completed),
        "forced_flag_disagreements": [item.grade["trial_path"] for item in completed
                                      if bool(item.raw["forced"]) != (item.raw["transition"] == "forced")],
    }


def _fmt(value):
    if value is None:
        return "n/a"
    if isinstance(value, float):
        return f"{value:.6g}"
    if isinstance(value, (list, dict, tuple)):
        return _json(value)
    return str(value)


def _table(headers, rows):
    def escape(value):
        return _fmt(value).replace("|", r"\|").replace("\r", " ").replace("\n", " ")

    return ["", "| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |",
            *("| " + " | ".join(map(escape, row)) + " |" for row in rows), ""]


def _write_summary(out, summary, attempts, forces):
    s = summary
    lines = [
        f"# MATH-500 offline report · {s['n']}/100 planned", "",
        "## Run totals", "",
        f"- Correct {s['correct']}/{s['n']}, forced {s['forced']}/{s['n']}, "
        f"early EOS {s['early_eos']}/{s['n']}.",
        f"- Gross energy {_fmt(s['gross_j'])} J. Valid energy for {s['energy_n']}/{s['n']} "
        f"completed trials totals {_fmt(s['observed_gross_j'])} J.",
        f"- Summed session elapsed time {_fmt(s['elapsed_s'])} s. Completed request time "
        f"{_fmt(s['active_s'])} s.",
        f"- Stop basis {_fmt(s['stop_basis'])}. Count at stop request {_fmt(s['count_at_stop_request'])}.",
        f"- Interrupted attempts {s['interrupted']}, retried attempts {s['retried_attempts']}, "
        f"pending interventions {s['pending_interventions']}.",
        f"- Accuracy {_fmt(s['accuracy'])}. Mean gross J/request {_fmt(s['mean_j_per_request'])}. "
        f"Accuracy per joule {_fmt(s['accuracy_per_joule'])} correct/J. "
        f"Gross J/correct {_fmt(s['joules_per_correct'])}.",
        f"- Force rate {_fmt(s['forced_rate'])}. Forced accuracy {_fmt(s['forced_accuracy'])}. "
        f"Natural accuracy {_fmt(s['natural_accuracy'])}. Valid box rate {_fmt(s['valid_answer_rate'])}. "
        f"Answer cap rate {_fmt(s['answer_cap_rate'])}.",
        f"- Answer-phase EOS sensitivity accuracy {_fmt(s['eos_only']['accuracy'])} "
        f"({s['eos_only']['correct']}/{s['eos_only']['n']}).",
        f"- Forced trials consumed {_fmt(s['forced_gross_j'])} J "
        f"(share {_fmt(s['forced_energy_share'])}) and answered {s['correct_forced']}/{s['forced']} correctly.",
        f"- Completed prefix SHA-256 \x60{_fmt(s['reconciliation']['completed_prefix_sha256'])}\x60. "
        f"Last completed position {_fmt(s['reconciliation']['last_completed_position'])}. "
        f"First uncompleted ID {_fmt(s['reconciliation']['first_uncompleted_id'])}.",
        "",
        "Gross energy estimates CPU + GPU + ANE component energy for the machine during each request. "
        "The primary energy metrics require valid coverage for every completed request.",
        "",
        "## Descriptive 95% intervals",
        *_table(["Measure", "Interval"], s["intervals_95"].items()),
        "Accuracy and force rate use Wilson intervals. Energy intervals use 10,000 question-level "
        "bootstrap resamples with seed 4242 and percentile endpoints at 2.5 and 97.5.",
        "Time-based stopping can favor shorter questions. These intervals do not cover arbitrary "
        "stopping, thermal drift, grader error or all decoding variability. With one draw per item, "
        "question and sampling variation are mixed.",
        "",
        "## Sessions",
        *_table(["Session", "Start UTC / ns", "Stop UTC / ns", "Elapsed s", "Session J",
                 "Interrupted J", "Outside attempts J", "Stop request count", "Stop", "Fault"],
                [(row["session_id"], row["start_utc"] or row["start_ns"],
                  row["stop_utc"] or row["end_ns"], row["elapsed_s"], row["session_j"],
                  row["interrupted_gross_j"], row["outside_attempt_gross_j"], row["count_at_stop_request"],
                  row["stop"], row["fault"]) for row in s["sessions"]]),
        "## Breakdowns",
    ]
    for field, groups in s["groups"].items():
        lines.extend([f"### {field.replace('_', ' ').capitalize()}",
                      *_table(["Group", "N", "Correct", "Accuracy", "Forced", "Valid boxes", "Answer caps",
                               "Energy N", "Gross J", "Mean J/request", "Correct/J"],
                              [(label, *(row[key] for key in (
                                  "n", "correct", "accuracy", "forced", "valid_answers", "answer_caps",
                                  "energy_n", "gross_j", "mean_j_per_request", "accuracy_per_joule")))
                               for label, row in groups.items()])])
    lines.extend([
        "## Grading and reconciliation",
        *_table(["Transition", *OUTCOMES],
                [(label, *(row[outcome] for outcome in OUTCOMES))
                 for label, row in s["transition_outcomes"].items()]),
        f"Exact matches {s['exact_matches']}. Symbolic matches {s['symbolic_matches']}. "
        f"Format compliant {s['valid_answers']}. Grader failures {s['grader_failures']}. "
        f"Blind audit rows {s['audit_n']}.",
        "",
        f"Completion, power export and grade rows "
        f"{s['reconciliation']['completion_rows']}/{s['reconciliation']['measurement_rows']}/"
        f"{s['reconciliation']['grade_rows']}. Unique trial keys "
        f"{s['reconciliation']['matched_unique_trial_keys']}. Ordered prefix valid "
        f"{s['reconciliation']['ordered_prefix_valid']}. Transition counts reconcile "
        f"{s['reconciliation']['transitions_reconcile']}. Force reconciliation issues "
        f"{len(s['force_reconciliation_issues'])}. See [summary.json](summary.json) for affected IDs.",
        "",
        "## Distributions",
        *_table(["Measure", "N", "Missing", "Total", "Mean", "Median", "P90", "P95", "Max",
                 "Top decile N", "Top decile share"],
                [(name, *(row[key] for key in ("n", "missing", "total", "mean", "median", "p90",
                                              "p95", "max", "top_10pct_count", "top_10pct_share")))
                 for name, row in s["distributions"].items()]),
        "Distribution rows use the available measurements and show coverage. "
        "Reasoning lengths are capped. Forced and natural trials can differ in difficulty, "
        "so these results cannot identify the effect of forcing.",
        "",
        "Exact reasoning loops use contiguous repeats of periods 1–32 spanning at least 128 tokens. "
        f"Flagged attempts {len(s['exact_loops'])}. This diagnostic misses semantic repetition.",
        "",
        f"Trials with a meter interval over 500 ms at an edge {_fmt(s['coarse_edge_trials'])}.",
        "",
        "[Length distributions](lengths.png) · [Accuracy vs gross energy](accuracy_vs_gross_joules.png)",
        "",
        "## Thermal drift",
        "",
        "Compare points within a session, phase and 1,024-token context band. "
        "Workload varies over time, so differences are descriptive. Thermal change lines indicate "
        "the new state in grey (nominal or unknown), gold (fair), orange (serious) or red (critical).",
        *_table(["Session", "Session thermal seconds", "Attempt thermal seconds", "Changes"],
                [(row["session_id"], row["session_thermal_seconds"], row["trial_thermal_seconds"],
                  row["thermal_change_count"]) for row in s["sessions"]]),
        f"Serious or critical trials {_fmt(s['thermal_flagged_ids'])}. "
        f"Excluded intervals {_fmt(s['thermal_exclusions'])}.",
        "",
        "[Interval samples](thermal_intervals.csv) · [Thermal changes](thermal_changes.csv)",
        "",
        *_table(["Session", "Phase", "Context band start", "Intervals", "Available readings", "Plot"],
                [(row["session_id"], row["phase"], row["context_band_start"], row["intervals"],
                  row["metric_counts"], f"[Drift plot]({row['plot']})") for row in s["thermal_strata"]]),
        "## Forced interventions", "",
        f"{s['force_ids']} force IDs across {s['force_event_rows']} event rows, "
        f"including {s['unique_completed_questions_forced']} unique completed questions forced.",
        *_table(["Force ID", "Position", "Question", "Status", "Finish", "Grade", "Gross J", "Record"],
                [(row["force_id"], row["position"], row["unique_id"], row["status"], row["finish_reason"],
                  row["grade"], row["gross_j"], f"[Open]({row['record']})" if row["record"] else None)
                 for row in forces]),
        "## Attempt records",
        *_table(["Position", "Question", "Session", "Attempt", "Transition", "Grade", "Record"],
                [(item.raw["position"], item.raw["unique_id"], item.raw["session_id"],
                  item.raw["attempt"], item.raw["transition"], item.grade["status"],
                  f"[Open]({item.record})") for item in attempts]),
    ])
    (out / "summary.md").write_text("\n".join(lines), encoding="utf-8")


def _reserve_report(run):
    for number in count(1):
        out = run / f"report-{number:03d}"
        try:
            out.mkdir()
        except FileExistsError:
            continue
        return out


def report(run: Path) -> dict:
    """Grade and summarize saved sessions, writing a new report directory on each call."""
    run = run.resolve(strict=True)
    if not run.is_dir():
        raise NotADirectoryError(run)
    if threading.current_thread() is not threading.main_thread():
        raise RuntimeError("The pinned Math-Verify timeouts require the main thread")
    actual_version = version("math-verify")
    if actual_version != MATH_VERIFY_VERSION:
        raise RuntimeError(f"Expected Math-Verify {MATH_VERIFY_VERSION}, found {actual_version}")

    references = {row["unique_id"]: row for row in _read_jsonl(DATA)}
    with (HERE / "order.csv").open(encoding="utf-8", newline="") as file:
        expected = {int(row["position"]): row["unique_id"] for row in csv.DictReader(file)}
    sessions = _load_sessions(run)
    attempts = _load_attempts(run, sessions, references)
    completed = [item for item in attempts if item.completed]
    forced, force_issues = _forced_rows(sessions, attempts, references)
    points, changes, session_rows, exclusions = _thermal_exports(sessions, attempts)
    reconciliation = _reconcile(attempts, completed, expected)

    groups = {}
    for field in ("subject", "level", "has_asy", "transition"):
        labels = TRANSITIONS if field == "transition" else (False, True) if field == "has_asy" else ()
        grouped = {label: [] for label in labels}
        for item in completed:
            grouped.setdefault(item.raw[field], []).append(item)
        groups[field] = {str(label): _metrics(items) for label, items in grouped.items()}
    by_transition = defaultdict(Counter)
    for item in completed:
        by_transition[item.raw["transition"]][item.grade["outcome"]] += 1
    all_transitions = dict.fromkeys((*TRANSITIONS, *by_transition))
    eos_only = [item for item in completed if item.raw["finish_reason"] == "eos"]
    status_path = run / "status.json"
    status = _read_json(status_path) if status_path.exists() else {}
    last_session = max(session_rows, key=lambda row: row["start_ns"] or 0, default={})
    stop = last_session.get("stop")
    stop_details = stop if isinstance(stop, dict) else {}
    summary = {
        **_metrics(completed),
        "dataset_n": 500, "planned_n": 100, "scoring_version": SCORING_VERSION,
        "grading_config": {"math_verify": actual_version, "latex_extraction": asdict(LATEX),
                           "math_span": r"\[...\]", "parse": PARSE_OPTIONS, "verify": VERIFY_OPTIONS},
        "elapsed_s": _complete_sum([row["elapsed_s"] for row in session_rows]) if session_rows else None,
        "active_s": _complete_sum([_finite(item.raw["elapsed_s"], nonnegative=True) for item in completed]),
        "stop_basis": (stop_details.get("basis") or stop_details.get("reason")
                       or status.get("stop_basis") or stop),
        "count_at_stop_request": (last_session["count_at_stop_request"]
                                  if last_session.get("count_at_stop_request") is not None
                                  else status.get("count_at_stop_request")),
        "last_saved_status": status,
        "sessions": session_rows,
        "interrupted": len(attempts) - len(completed),
        "interrupted_attempts": [item.grade["trial_path"] for item in attempts if not item.completed],
        "retried_attempts": sum(item.raw["attempt"] > min_attempt for item, min_attempt in
                                _attempt_minima(attempts)),
        "early_eos": groups["transition"]["early_eos"]["n"],
        "early_eos_rate": _ratio(groups["transition"]["early_eos"]["n"], len(completed)),
        "forced_accuracy": groups["transition"]["forced"]["accuracy"],
        "natural_accuracy": groups["transition"]["natural"]["accuracy"],
        "correct_forced": groups["transition"]["forced"]["correct"],
        "forced_gross_j": groups["transition"]["forced"]["gross_j"],
        "eos_only": _metrics(eos_only),
        "groups": groups,
        "transition_outcomes": {label: {outcome: by_transition[label][outcome] for outcome in OUTCOMES}
                                for label in all_transitions},
        "exact_matches": sum(item.grade["exact"] for item in completed),
        "symbolic_matches": sum(item.grade["symbolic"] for item in completed),
        "grader_failures": sum(item.grade["grader_failure"] is not None for item in completed),
        "grade_status_counts": dict(Counter(item.grade["status"] for item in completed)),
        "reconciliation": reconciliation,
        "force_ids": len(forced), "force_event_rows": sum(row["event_count"] for row in forced),
        "force_status_counts": dict(Counter(row["status"] for row in forced)),
        "pending_interventions": sum(row["status"] == "pending" for row in forced),
        "unique_completed_questions_forced": len({
            item.raw["unique_id"] for item in completed if item.raw["transition"] == "forced"}),
        "force_reconciliation_issues": force_issues,
        "distributions": {
            "reasoning_tokens": _distribution([len(item.raw["reasoning_ids"]) for item in completed]),
            "answer_tokens": _distribution([len(item.raw["answer_ids"]) for item in completed]),
            "elapsed_s": _distribution([_finite(item.raw["elapsed_s"], nonnegative=True) for item in completed]),
            "gross_j": _distribution([item.energy for item in completed]),
        },
        "exact_loops": [{**_trial_key(item.raw), "position": item.raw["position"], **item.loop}
                        for item in attempts if item.loop],
        "thermal_flagged_ids": sorted({item.raw["unique_id"] for item in attempts
                                      if item.thermal_flag or item.grade["thermal_event_flag"]}),
        "thermal_flagged_attempts": [item.grade["trial_path"] for item in attempts
                                     if item.thermal_flag or item.grade["thermal_event_flag"]],
        # Meter samples straddling a request's edges limit how exactly energy is attributed.
        "coarse_edge_trials": [
            {"trial_path": item.grade["trial_path"],
             "edge_interval_s": item.raw["measurements"]["edge_interval_ns"] / 1e9}
            for item in completed
            if (item.raw["measurements"].get("edge_interval_ns") or 0) > 500_000_000],
        "thermal_exclusions": exclusions, "thermal_intervals": len(points),
        "instrument_scope": "Estimated machine CPU + GPU + ANE component energy during request windows",
        "limitations": [
            "A time-stopped prefix does not estimate full-benchmark accuracy with optional-stopping guarantees.",
            "Workload varies over time. Thermal drift is descriptive.",
            "Intervals omit arbitrary stopping, thermal drift, grader error and some decoding variation.",
            "Forced and natural cases differ in difficulty. Their scores do not identify a forcing effect.",
        ],
    }
    summary["forced_energy_share"] = _ratio(summary["forced_gross_j"], summary["gross_j"])
    bootstrap = _bootstrap(completed)
    summary["bootstrap"] = bootstrap
    summary["intervals_95"] = {
        "Accuracy": _wilson(summary["correct"], summary["n"]),
        "Force rate": _wilson(summary["forced"], summary["n"]),
        "Mean gross J/request": bootstrap["mean_j_per_request"],
        "Accuracy per joule": bootstrap["accuracy_per_joule"],
    }

    audit_items = [item for item in completed if item.grade["audit_reasons"]]
    rng = np.random.default_rng(4242)
    audit_rows = []
    for index, item_index in enumerate(rng.permutation(len(audit_items)), 1):
        item = audit_items[item_index]
        audit_id = f"audit-{index:04d}"
        item.grade["audit_id"] = audit_id
        audit_rows.append({
            "audit_id": audit_id, "response": item.raw["response"], "reference": item.grade["reference"],
            "extracted_raw": item.grade["extracted_raw"], "audit_reasons": item.grade["audit_reasons"],
        })
    summary["audit_n"] = len(audit_rows)

    out = _reserve_report(run)
    summary["report_dir"] = str(out)
    (out / "records").mkdir()
    for item in attempts:
        _write_record(out, item)
    _write_jsonl(out / "grades.jsonl", [item.grade for item in attempts])
    _write_jsonl(out / "audit_blinded.jsonl", audit_rows)
    _write_csv(out / "forced.csv", forced, (
        "force_id", *TRIAL_KEY, "position", "level", "subject", "seed", "status",
        "reasoning_tokens", "answer_tokens", "insertion_token_offset", "insertion_byte_offset",
        "requested_ns", "applied_ns", "transition_elapsed_s", "finish_reason", "extracted_answer",
        "reference", "grade", "elapsed_s", "gross_j", "record",
    ))
    measurements = []
    for item in attempts:
        trial = item.raw
        idle_w = sessions[trial["session_id"]]["metadata"].get("idle_w")
        adjusted = (item.energy - idle_w * trial["elapsed_s"]
                    if idle_w is not None and item.energy is not None else None)
        measurements.append({
            "idle_w": idle_w, "idle_adjusted_j": adjusted,
            "negative_adjustment": adjusted < 0 if adjusted is not None else None,
            **trial["measurements"], **_trial_key(trial), "position": trial["position"],
            "start_ns": trial["start_ns"], "end_ns": trial["end_ns"], "elapsed_s": trial["elapsed_s"],
            "completed": item.completed, "gross_j_for_score": item.energy,
            "thermal_flag": item.thermal_flag or item.grade["thermal_event_flag"],
            "reasoning_tokens": len(trial["reasoning_ids"]), "answer_tokens": len(trial["answer_ids"]),
            "trial_path": item.grade["trial_path"],
        })
    _write_csv(out / "measurements.csv", measurements, (
        *TRIAL_KEY, "position", "start_ns", "end_ns", "elapsed_s", "gross_j", "gross_j_for_score", "valid",
        "thermal_start", "thermal_end", "thermal_max", "thermal_seconds", "thermal_flag",
    ))
    _write_csv(out / "thermal_intervals.csv", points, (
        *TRIAL_KEY, "position", "phase", "context_length", "context_band_start", "start_ns", "end_ns",
        "elapsed_session_s", *DRIFT_FIELDS, "partial",
    ))
    _write_csv(out / "thermal_changes.csv", changes, ("session_id", "time_ns", "elapsed_session_s", "old", "new"))
    summary["thermal_strata"] = _plots(out, completed, groups, points, changes)
    _write_summary(out, summary, attempts, forced)
    summary = _json_safe(summary)
    (out / "summary.json").write_text(_json(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def _attempt_minima(attempts):
    first = {}
    keyed = []
    for item in attempts:
        key = (item.raw["run_id"], item.raw["unique_id"], item.raw["replicate"])
        first[key] = min(item.raw["attempt"], first.get(key, item.raw["attempt"]))
        keyed.append((item, key))
    return ((item, first[key]) for item, key in keyed)
