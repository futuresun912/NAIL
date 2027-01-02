"""Stratify saved Corel5k predictions by positive support in visible labels."""

import argparse
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import MASKS, defaults, method_name, versions, write
from nail.data import load, split


def by_support(weak, y, scores, mask):
    """Compare each scored positive to all scored negatives on its row.

    The groups split the positives, not the competing negatives. Ties count
    as errors, as for RS. Each eligible positive contributes one vote here.
    """
    count = (weak > 0).sum(0)
    target = (y > 0) & mask
    negative = mask & ~target
    i, j = np.nonzero(target & negative.any(1)[:, None])
    wins = ((scores[i] < scores[i, j, None]) & negative[i]).sum(1)
    fraction = wins / negative.sum(1)[i]
    predicted = (scores > 0.5) & mask
    for group, cols in [
        ("0-5", count <= 5),
        ("6-20", (count > 5) & (count <= 20)),
        ("21+", count > 20),
    ]:
        tp = (predicted[:, cols] & target[:, cols]).sum()
        n = target[:, cols].sum()
        pos = predicted[:, cols].sum()
        usable = fraction[cols[j]]
        if not len(usable):
            continue
        yield {
            "support": group,
            "columns": int(cols.sum()),
            "positives": int(n),
            "ranked": len(usable),
            "predictions": int(pos),
            "win_fraction": float(usable.mean()),
            "recall": float(tp / n),
            "f1": float(2 * tp / (n + pos)),
        }


def run(root, balanced=False, support=False, context=False, calibrated=False):
    xs, y = load("corel5k")
    data = [x[:, :0] for x in xs], y
    del xs
    rows = []
    groups = defaultdict(list)
    flags = (True, balanced, support, context, calibrated)
    models = ("start", *versions(*flags))
    for seed in defaults(*flags):
        t = split(data, seed, limit=2000)
        with np.load(root / f"corel5k_{seed:03}.npz") as z:
            for key in MASKS:
                np.testing.assert_array_equal(z[key], getattr(t, key))
            for model in models:
                scores = z[model]
                if not np.isfinite(scores).all() or scores.shape != t.y.shape:
                    raise ValueError("Invalid scores")
                for task, mask in (("hidden", t.hidden), ("holdout", t.holdout)):
                    for result in by_support(t.weak, t.y, scores, mask):
                        rows.append(dict(seed=seed, task=task, model=model, **result))
                        groups[task, result["support"], model].append(result)
    summary = []
    for (task, group, model), items in sorted(groups.items()):
        values = {k: mean(r[k] for r in items) for k in items[0] if k != "support"}
        summary.append(
            dict(task=task, support=group, model=model, n=len(items), **values)
        )
    write(root / "frequency_trials.csv", rows)
    mode = method_name(*flags)
    write(root / f"{mode}_frequency.csv", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    versions_cli = cli.add_mutually_exclusive_group()
    versions_cli.add_argument(
        "--calibrated", action="store_true", help="Compare v9 with v8"
    )
    versions_cli.add_argument(
        "--context", action="store_true", help="Compare v8 with v7"
    )
    versions_cli.add_argument(
        "--support", action="store_true", help="Compare v7 with v6"
    )
    versions_cli.add_argument(
        "--balanced", action="store_true", help="Compare v6 with v5"
    )
    args = cli.parse_args()
    mode = method_name(True, args.balanced, args.support, args.context, args.calibrated)
    run(
        args.root or Path("runs") / mode,
        args.balanced,
        args.support,
        args.context,
        args.calibrated,
    )
