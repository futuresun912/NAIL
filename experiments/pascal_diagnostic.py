"""How far could moving a threshold improve the frozen Pascal07 predictions?

The bounds use hidden targets after evaluation. They cannot be deployed or
used to fit a model. No threshold or new prediction is returned.
"""

import argparse
import sys
from pathlib import Path
from statistics import mean

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import MASKS, defaults, method_name, versions, write
from nail.data import load, split


def maximum_correct(target, scores):
    """Count correct predictions at the best cut, treating ties as a group."""
    target, scores = np.asarray(target), np.asarray(scores)
    if (
        target.ndim != 1
        or target.shape != scores.shape
        or not np.isfinite(scores).all()
    ):
        raise ValueError("Expected finite paired vectors")
    if not np.isin(target, [0, 1]).all():
        raise ValueError("Expected binary targets")
    if not len(target):
        return 0
    # Start with no positives. Moving a score group across the threshold
    # gains one correct decision per positive and loses one per negative.
    order = np.argsort(-scores, kind="stable")
    ordered = scores[order]
    last = np.r_[ordered[:-1] != ordered[1:], True]
    gains = np.where(target[order] > 0, 1, -1).cumsum()
    return int((target == 0).sum() + gains[last].max(initial=0))


def diagnose(t, scores):
    if scores.shape != t.y.shape or not np.isfinite(scores).all():
        raise ValueError("Invalid scores")
    h = t.hidden
    y, p = t.y[h], scores[h]
    correct = ((p > 0.5) == (y > 0)).sum()
    fp = ((p > 0.5) & (y == 0)).sum()
    fn = ((p <= 0.5) & (y > 0)).sum()
    best = maximum_correct(y, p)
    by_label = sum(maximum_correct(t.y[m, j], scores[m, j]) for j, m in enumerate(h.T))
    if not correct <= best <= by_label <= len(p) or correct + fp + fn != len(p):
        raise ValueError("Invalid threshold bounds")
    return {
        "hs": correct / len(p),
        "false_positives": int(fp),
        "false_negatives": int(fn),
        "all_negative_hs": float((y == 0).mean()),
        "oracle_global_hs": best / len(p),
        "oracle_per_label_hs": by_label / len(p),
    }


def run(root, context=False, calibrated=False):
    mode = method_name(support=True, context=context, calibrated=calibrated)
    models = (
        *versions(support=True, context=context, calibrated=calibrated),
        "linear",
        "unrestricted",
    )
    views, y = load("pascal07")
    data = [x[:, :0].copy() for x in views], y
    del views
    trials = []
    for seed in defaults(support=True, context=context, calibrated=calibrated):
        t = split(data, seed, limit=2000)
        with np.load(root / f"pascal07_{seed:03}.npz") as z:
            for field in MASKS:
                np.testing.assert_array_equal(z[field], getattr(t, field))
            for model in models:
                if model == "linear" and seed > 10:
                    continue
                trials.append(dict(seed=seed, model=model, **diagnose(t, z[model])))
    summary = []
    for suite, main in (("main", True), ("confirm", False)):
        for model in models:
            items = [
                r for r in trials if (r["seed"] <= 10) == main and r["model"] == model
            ]
            if items:
                summary.append(
                    dict(
                        suite=suite,
                        model=model,
                        n=len(items),
                        **{
                            k: mean(r[k] for r in items)
                            for k in items[0]
                            if k not in ("seed", "model")
                        },
                    )
                )
    write(root / "pascal_trials.csv", trials)
    write(root / f"{mode}_pascal.csv", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--calibrated", action="store_true", help="Diagnose v9 and v8")
    modes.add_argument("--context", action="store_true", help="Diagnose v8 and v7")
    args = cli.parse_args()
    mode = method_name(support=True, context=args.context, calibrated=args.calibrated)
    run(args.root or Path("runs") / mode, args.context, args.calibrated)
