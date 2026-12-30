"""Report fixed-length decode energy from saved trials and meter logs."""
import argparse
import csv
import json
import math
from pathlib import Path

NS = 1_000_000_000
BAND_TOKENS = 2048
CHANNELS = {"cpu": "cpu_total_mj", "gpu": "gpu_mj", "dram": "dram_mj", "ane": "ane_mj"}
SHIFTS = (-1, 0, 1, 2)
ARMS = ("bf16", "q4")
WINDOWS = {
    "band_1": (0, 1), "band_2": (1, 2), "band_3": (2, 3), "band_4": (3, 4),
    "first_2048": (0, 1), "full_8192": (0, 4),
}
ENERGY_KEYS = ("pdtr", "zeus", *CHANNELS)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_meter(path, columns, max_gap_ns, cumulative=False):
    samples = []
    with path.open(newline="", encoding="utf-8") as stream:
        for line, row in enumerate(csv.DictReader(stream), start=2):
            try:
                start, end = int(row["start_ns"]), int(row["end_ns"])
                values = {key: float(row[column]) for key, column in columns.items()}
            except (KeyError, TypeError, ValueError) as exc:
                raise ValueError(f"{path.name}:{line}: invalid meter row") from exc
            label = f"{path.name}:{line}"
            require(0 <= start <= end, f"{label}: invalid observation timestamps")
            midpoint = (start + end) // 2
            require(all(math.isfinite(v) and v >= 0 for v in values.values()),
                    f"{label}: invalid meter value")
            if samples:
                previous, old = samples[-1]
                require(0 < midpoint - previous < max_gap_ns,
                        f"{label}: nonmonotonic timestamps or excessive sample gap")
                if cumulative:
                    require(all(values[k] >= old[k] for k in columns),
                            f"{label}: cumulative energy counter decreased")
            if not cumulative:
                require(values["pdtr"] > 0, f"{label}: PDTR must be positive")
            samples.append((midpoint, values))
    require(len(samples) >= 2, f"{path.name}: expected at least two observations")
    return samples


def load_trials(directory):
    trials = []
    for number in range(1, 5):
        path = directory / f"trial-{number}.json"
        trial = json.loads(path.read_text(encoding="utf-8"))
        require(isinstance(trial, dict), f"{path.name}: expected a JSON object")
        for key in ("arm", "seed", "prompt_ids", "ids", "boundaries_ns"):
            require(key in trial, f"{path.name}: missing {key}")
        arm, seed, prompt, ids, points = (
            trial[k] for k in ("arm", "seed", "prompt_ids", "ids", "boundaries_ns")
        )
        require(arm in ARMS and type(seed) is int, f"{path.name}: invalid arm or seed")
        require(isinstance(prompt, list) and all(type(i) is int and i >= 0 for i in prompt),
                f"{path.name}: invalid prompt IDs")
        require(isinstance(ids, list) and len(ids) == 4 * BAND_TOKENS
                and all(type(i) is int and i >= 0 for i in ids),
                f"{path.name}: expected 8192 sampled token IDs")
        require(isinstance(points, list) and len(points) == 5
                and all(type(t) is int and t >= 0 for t in points)
                and all(a < b for a, b in zip(points, points[1:])),
                f"{path.name}: expected five strictly increasing decode timestamps")
        if trials:
            require(prompt == trials[0]["prompt_ids"], f"{path.name}: prompt mismatch")
            require(points[0] >= trials[-1]["boundaries_ns"][-1],
                    f"{path.name}: decode intervals are out of order or overlap")
        trials.append(dict(number=number, arm=arm, seed=seed, prompt_ids=prompt,
                           boundaries_ns=points))

    a, b, c, d = (trial["arm"] for trial in trials)
    require(a == d and b == c and a != b, "expected ABBA trial order")
    pairs = {}
    for trial in trials:
        pair = pairs.setdefault(trial["seed"], {})
        require(trial["arm"] not in pair, f"seed {trial['seed']}: duplicate arm")
        pair[trial["arm"]] = trial["number"]
    require(len(pairs) == 2 and all(set(pair) == set(ARMS) for pair in pairs.values()),
            "expected two distinct seeds with both arms per seed")
    return trials, pairs


def integrate(samples, start, end, label, cumulative=False):
    """Integrate left-held watts or prorate cumulative mJ over observed intervals."""
    require(samples[0][0] <= start < end <= samples[-1][0],
            f"{label}: window is outside observed meter coverage")
    energy = dict.fromkeys(samples[0][1], 0.0)
    for (left, before), (right, after) in zip(samples, samples[1:]):
        if left >= end:
            break
        overlap = min(right, end) - max(left, start)
        if overlap <= 0:
            continue
        for key in energy:
            if cumulative:
                energy[key] += (after[key] - before[key]) * (overlap / (right - left))
            else:
                energy[key] += before[key] * (overlap / NS) * 1000
    return energy


def metrics(tokens, seconds, energy):
    return dict(tokens=tokens, seconds=seconds, tokens_per_s=tokens / seconds,
                pdtr_w=energy["pdtr"] / 1000 / seconds, energy_mj=energy,
                mj_per_token={key: energy[key] / tokens for key in ENERGY_KEYS})


def measure(trial, smc, zeus, shift):
    points = trial["boundaries_ns"]
    windows = {}
    for name, (left, right) in WINDOWS.items():
        start, end = points[left], points[right]
        delta = shift * NS
        label = f"trial-{trial['number']} {name}, shift {shift:+d} s"
        energy = integrate(smc, start + delta, end + delta, f"{label} PDTR")
        components = integrate(zeus, start + delta, end + delta, f"{label} Zeus",
                               cumulative=True)
        energy.update(components, zeus=sum(components.values()))
        require(all(math.isfinite(v) and v >= 0 for v in energy.values())
                and all(energy[key] > 0 for key in ENERGY_KEYS if key != "ane"),
                f"{label}: invalid energy (zero is allowed for ANE)")
        windows[name] = metrics((right - left) * BAND_TOKENS, (end - start) / NS, energy)
    return windows


def pool(rows):
    return metrics(sum(row["tokens"] for row in rows), sum(row["seconds"] for row in rows),
                   {key: sum(row["energy_mj"][key] for row in rows) for key in ENERGY_KEYS})


def compare(arms):
    bf16, q4 = (arms[arm]["mj_per_token"] for arm in ARMS)
    return dict(arms=arms, savings_pct={
        key: 100 * (1 - q4[key] / bf16[key]) if bf16[key] else None
        for key in ENERGY_KEYS
    })


def summarize(trials, pairs, smc, zeus):
    results = {}
    for shift in SHIFTS:
        per_trial = {trial["number"]: measure(trial, smc, zeus, shift) for trial in trials}
        paired = {
            seed: {name: compare({arm: per_trial[number][name]
                                  for arm, number in pair.items()}) for name in WINDOWS}
            for seed, pair in pairs.items()
        }
        pooled = {
            name: compare({arm: pool([per_trial[pair[arm]][name] for pair in pairs.values()])
                           for arm in ARMS})
            for name in WINDOWS
        }
        results[shift] = dict(per_trial=per_trial, paired=paired, pooled=pooled)
    return dict(
        method=dict(pdtr="Gross internal DC sensor, left-held from observation midpoint",
                    zeus="CPU + GPU + DRAM + ANE, cumulative mJ prorated between midpoints",
                    shift="Both integration windows translated by the stated seconds",
                    max_gap_s_exclusive={"smc": 0.6, "zeus": 1.5}),
        trials=[{key: value for key, value in trial.items() if key != "prompt_ids"}
                for trial in trials],
        prompt_tokens=len(trials[0]["prompt_ids"]), pairs=pairs, shifts_s=SHIFTS,
        results_by_shift_s=results,
    )


def report(summary):
    headings = {
        "band_1": "1–2048", "band_2": "2049–4096", "band_3": "4097–6144",
        "band_4": "6145–8192", "first_2048": "First 2048", "full_8192": "Full 8192",
    }
    lines = [
        "# Fixed-length decode energy", "",
        "Four trials used the same prompt and 8192 sampled tokens each. "
        "Replicates are paired by seed. Pooled values divide total energy by total tokens "
        "and total tokens by total decode time for each arm.", "",
        "PDTR is gross internal DC telemetry, held from each observation midpoint. "
        "Zeus sums CPU, GPU, DRAM and ANE counter increments prorated between midpoints. "
        "Wall power was unmeasured.", "",
        "Observation timing and sensor update lag can change the savings, especially in "
        "short windows. Positive shifts integrate later observations for both meters. "
        "The shifts probe timing sensitivity and provide no calibration. "
        "Two pairs on one prompt give a descriptive comparison.", "",
    ]
    nominal = summary["results_by_shift_s"][0]
    groups = [
        (f"Seed {seed} (BF16 trial {pair['bf16']}, Q4 trial {pair['q4']})",
         nominal["paired"][seed], seed)
        for seed, pair in summary["pairs"].items()
    ]
    groups.append(("Pooled", nominal["pooled"], None))
    for title, windows, seed in groups:
        lines.extend([
            f"## {title}", "",
            "Observed timing. Energy columns use mJ/token.", "",
            "| Decode tokens | Arm | tok/s | PDTR W | PDTR | Zeus | CPU | GPU | DRAM | ANE |",
            "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|",
        ])
        for name, row in windows.items():
            for arm in ARMS:
                value = row["arms"][arm]
                energy = " | ".join(f"{value['mj_per_token'][key]:.3f}" for key in ENERGY_KEYS)
                lines.append(f"| {headings[name]} | {arm} | {value['tokens_per_s']:.2f} | "
                             f"{value['pdtr_w']:.3f} | {energy} |")
        lines.extend([
            "", "Q4 savings vs. BF16 (%). Positive values favor Q4. "
            "Each cell gives PDTR / Zeus.", "",
            "| Decode tokens | −1 s | 0 s | +1 s | +2 s |",
            "|---|---:|---:|---:|---:|",
        ])
        for name in WINDOWS:
            cells = []
            for shift in SHIFTS:
                shifted = summary["results_by_shift_s"][shift]
                comparison = shifted["pooled"] if seed is None else shifted["paired"][seed]
                savings = comparison[name]["savings_pct"]
                cells.append(f"{savings['pdtr']:+.2f} / {savings['zeus']:+.2f}")
            lines.append(f"| {headings[name]} | " + " | ".join(cells) + " |")
        lines.append("")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    directory = parser.parse_args().output_dir
    try:
        trials, pairs = load_trials(directory)
        smc = load_meter(directory / "models_smc.csv", {"pdtr": "PDTR"}, 600_000_000)
        zeus = load_meter(directory / "models_zeus.csv", CHANNELS, 1_500_000_000, cumulative=True)
        summary = summarize(trials, pairs, smc, zeus)
        json_output = json.dumps(summary, indent=2, allow_nan=False) + "\n"
        markdown = report(summary)
        (directory / "summary.json").write_text(json_output, encoding="utf-8")
        (directory / "report.md").write_text(markdown, encoding="utf-8")
    except (OSError, ValueError, csv.Error) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
