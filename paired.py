from collections.abc import Sequence
import random


def _percentile(sorted_values: list[float], p: float) -> float:
    pos = p * (len(sorted_values) - 1)
    lo = int(pos)
    hi = min(lo + 1, len(sorted_values) - 1)
    frac = pos - lo
    return sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo])


def paired_bootstrap_accuracy_delta(
    baseline: Sequence[bool],
    candidate: Sequence[bool],
    n_bootstrap: int = 10_000,
    seed: int = 20261225,
    confidence: float = 0.95,
) -> dict[str, float]:
    """Paired percentile bootstrap for accuracy delta (candidate - baseline)."""
    if len(baseline) != len(candidate):
        raise ValueError("baseline and candidate must have the same length.")
    n = len(baseline)
    if n == 0:
        raise ValueError("Input sequences must not be empty.")
    if n_bootstrap <= 0:
        raise ValueError("n_bootstrap must be positive.")
    if not (0.0 < confidence < 1.0):
        raise ValueError("confidence must be strictly between 0 and 1.")

    diffs = [int(c) - int(b) for b, c in zip(baseline, candidate, strict=True)]
    observed_delta = sum(diffs) / n

    rng = random.Random(seed)
    boot_deltas = sorted(sum(rng.choices(diffs, k=n)) / n for _ in range(n_bootstrap))

    alpha = 1.0 - confidence
    return {
        "delta": observed_delta,
        "ci_low": _percentile(boot_deltas, alpha / 2.0),
        "ci_high": _percentile(boot_deltas, 1.0 - alpha / 2.0),
    }
