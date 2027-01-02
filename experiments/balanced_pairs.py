"""Paired contrasts for v6–v9. Resample splits, keeping nested rates together."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import defaults, method_name, versions, write
from experiments.sweep import RATES, variants
from experiments.transfer import FIELDS


def index(rows, *keys):
    records = {}
    for row in rows:
        key = (int(row["seed"]), *(row[k] for k in keys))
        if key in records:
            raise ValueError(f"Duplicate record {key}")
        records[key] = row
    return records


def contrast(a, b, samples):
    """Paired mean difference and percentile interval across random splits."""
    delta = a - b
    if delta.ndim != 1 or not np.isfinite(delta).all():
        raise ValueError("Expected finite paired scores")
    lo, hi = np.quantile(delta[samples].mean(axis=1), [0.025, 0.975])
    return {
        "n": len(delta),
        "full_mean": a.mean(),
        "control_mean": b.mean(),
        "delta": delta.mean(),
        "low": lo,
        "high": hi,
        "wins": int((delta > 0).sum()),
        "ties": int((delta == 0).sum()),
        "losses": int((delta < 0).sum()),
    }


def read(path):
    with path.open(newline="") as stream:
        yield from csv.DictReader(stream)


def analyze(root, *, support=False, context=False, calibrated=False):
    flags = (False, True, support, context, calibrated)
    seeds = defaults(*flags)
    baseline, current = versions(*flags)
    models = (current, baseline, "start")
    # Share the same bootstrap indices across metrics, controls and rates.
    # Keep the two runs at their original relative sizes in every draw.
    rng = np.random.default_rng(2023)
    samples = np.hstack(
        [
            rng.choice(group, (10000, len(group)))
            for group in (
                [i for i, s in enumerate(seeds) if s <= 10],
                [i for i, s in enumerate(seeds) if s > 10],
            )
        ]
    )

    def compare(
        records,
        kernel,
        task,
        group,
        keys,
        methods,
        fields,
        missing=50,
        *,
        dataset="corel5k",
        prefix="",
    ):
        def values(m, field):
            # Average the five rates per seed before pooling across seeds.
            return np.array(
                [
                    np.mean([float(records[(s, *k, m)][prefix + field]) for k in keys])
                    for s in seeds
                ]
            )

        for field in fields:
            full = values(methods[0], field)
            for control in methods[1:]:
                other = values(control, field)
                row = dict(
                    kernel=kernel,
                    task=task,
                    support=group,
                    missing_pct=missing,
                    control=control,
                    metric=field,
                    **contrast(full, other, samples),
                )

                if support or context or calibrated:
                    row = {"dataset": dataset, **row}
                yield row

    trials = index(read(root / "trials.csv"), "dataset", "task", "model")
    frequency = index(read(root / "frequency_trials.csv"), "task", "support", "model")
    for task in ("hidden", "holdout"):
        for dataset in (
            ("corel5k", "pascal07")
            if support or context or calibrated
            else ("corel5k",)
        ):
            yield from compare(
                trials,
                "gaussian",
                task,
                "all",
                [(dataset, task)],
                models,
                FIELDS,
                dataset=dataset,
            )
        for group in ("0-5", "6-20", "21+"):
            yield from compare(
                frequency,
                "gaussian",
                task,
                group,
                [(task, group)],
                models,
                ("win_fraction", "recall", "f1"),
            )

    if calibrated:
        # v9 has two separate image controls and no v6–v8 linear sweep.
        return

    sweep = index(
        (
            row
            for folder in ("sweep", "confirm_sweep")
            for path in sorted((root / folder).glob("corel5k_*.csv"))
            for row in read(path)
        ),
        "missing_pct",
        "variant",
    )
    methods = (*variants(*flags[:4]), "start")
    expected = {(s, str(rate), m) for s in seeds for rate in RATES for m in methods}
    if set(sweep) != expected:
        raise ValueError("Expected complete main and confirmation sweeps")
    if support or context or calibrated:
        # At lower missing rates some splits have no hidden rare positives.
        yield from compare(
            sweep,
            "linear",
            "hidden",
            "0-5",
            [("50",)],
            methods,
            ("win_fraction", "recall", "f1"),
            prefix="rare_",
        )
    rates = [(str(r),) for r in RATES]
    for key in rates:
        yield from compare(
            sweep, "linear", "hidden", "all", [key], methods, FIELDS, key[0]
        )
    yield from compare(sweep, "linear", "hidden", "all", rates, methods, FIELDS, "mean")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--calibrated", action="store_true", help="Run paired v9 analysis"
    )
    modes.add_argument("--context", action="store_true", help="Run paired v8 analysis")
    modes.add_argument("--support", action="store_true", help="Run paired v7 analysis")
    args = cli.parse_args()
    mode = method_name(False, True, args.support, args.context, args.calibrated)
    root = args.root or Path("runs") / mode
    write(
        root / f"{mode}_pairs.csv",
        list(
            analyze(
                root,
                support=args.support,
                context=args.context,
                calibrated=args.calibrated,
            )
        ),
    )
