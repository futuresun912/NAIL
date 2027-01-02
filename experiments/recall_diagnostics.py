"""Measure recall and the cost in false positives on saved v9/v10 scores.

Use > 0.5 for both releases. For a separate diagnostic, choose a single v9
cutoff per split and task to match v10's predicted positive count. This
uses no ground truth. Keep v9 scores for ranking and apply the same global
cutoff to rare labels. Bootstrap paired splits within each seed cohort.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.balanced_pairs import contrast
from experiments.evidence import MASKS, defaults, write
from experiments.frequency import by_support
from nail.data import load, split
from nail.metrics import metrics


def matched_cutoff(scores, count):
    """Match a positive budget without breaking ties. Prefer fewer if equidistant."""
    s = np.asarray(scores, float)
    if (
        s.ndim != 1
        or not s.size
        or not np.isfinite(s).all()
        or not isinstance(count, (int, np.integer))
        or not 0 <= count <= s.size
    ):
        raise ValueError("Expected finite candidate scores and a feasible count")
    if count == 0:
        return float(s.max())
    boundary = s.size - count
    cut = np.partition(s, boundary)[boundary]
    # The only two candidates include or exclude the entire boundary group.
    exclude = np.count_nonzero(s > cut)
    include = np.count_nonzero(s >= cut)
    if count - exclude <= include - count:
        return float(cut)
    return float(np.nextafter(cut, -np.inf))


def decisions(y, scores, mask, cutoff):
    """Micro counts. Precision is zero if the model predicts no positives."""
    predicted = np.asarray(scores[mask], float) > cutoff
    positive = y[mask] > 0
    tp = int(np.count_nonzero(positive & predicted))
    pos = int(positive.sum())
    calls = int(predicted.sum())
    fp, fn = calls - tp, pos - tp
    return {
        "cutoff": cutoff,
        "entries": len(positive),
        "positives": pos,
        "predictions": calls,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "hs": 1 - (fp + fn) / len(positive),
        "precision": tp / max(1, calls),
        "recall": tp / max(1, pos),
        "f1": 2 * tp / max(1, calls + pos),
    }


def evaluate(name, seed, t, archive):
    """Verify split identity before forming any decision or reading scored targets."""
    for key in MASKS:
        np.testing.assert_array_equal(archive[key], getattr(t, key))
    scores = {model: archive[model] for model in ("v9", "v10")}
    for p in scores.values():
        if p.shape != t.y.shape or not np.all((p >= 0) & (p <= 1)):
            raise ValueError("Expected one probability per sample and label")
    rare = (t.weak > 0).sum(0) <= 5
    for task, mask in (("hidden", t.hidden), ("holdout", t.holdout)):
        count = np.count_nonzero(scores["v10"][mask] > 0.5)
        cut = matched_cutoff(scores["v9"][mask], count)
        for model, p in scores.items():
            common = {"dataset": name, "seed": seed, "task": task}
            groups = [("all", mask, metrics(t.y, p, mask)["ap"], "")]
            if name == "corel5k":
                # Compare rare positives to all scored negatives in the row.
                first = next(by_support(t.weak, t.y, p, mask), None)
                if first is None or first["support"] != "0-5":
                    raise ValueError("No eligible rare positives in the split")
                groups.append(("0-5", mask & rare, "", first["win_fraction"]))
            methods = [(model, 0.5)]
            if model == "v9":
                methods.append(("v9_matched", cut))
            for support, subset, ap, win in groups:
                for label, cutoff in methods:
                    yield dict(
                        **common,
                        support=support,
                        model=label,
                        **decisions(t.y, p, subset, cutoff),
                        ap=ap,
                        win_fraction=win,
                    )


def paired(rows, seeds):
    """Differences are v10 minus control. Fewer errors count as wins for FN/FP."""
    data = defaultdict(dict)
    for row in rows:
        group = data[row["dataset"], row["task"], row["support"]]
        key = row["seed"], row["model"]
        if key in group:
            raise ValueError("Duplicate trial")
        group[key] = row
    rng = np.random.default_rng(2023)
    main = np.asarray(seeds) <= 10
    samples = np.hstack(
        [rng.choice(np.flatnonzero(g), (10000, g.sum())) for g in (main, ~main)]
    )
    for (name, task, support), group in sorted(data.items()):
        ranking = "ap" if support == "all" else "win_fraction"
        for metric in ("hs", ranking, "f1", "precision", "recall", "fn", "fp"):
            values = {
                method: np.array([group[s, method][metric] for s in seeds])
                for method in ("v10", "v9", "v9_matched")
            }
            for control in ("v9", "v9_matched"):
                result = contrast(values["v10"], values[control], samples)
                if metric in ("fn", "fp"):
                    result["wins"], result["losses"] = result["losses"], result["wins"]
                yield dict(
                    dataset=name,
                    task=task,
                    support=support,
                    control=control,
                    metric=metric,
                    **result,
                )


def run(root):
    seeds = defaults(recall=True)
    rows = []
    for name in ("corel5k", "pascal07"):
        xs, y = load(name)
        data = [x[:, :0].copy() for x in xs], y
        del xs
        for seed in seeds:
            t = split(data, seed, limit=2000)
            with np.load(root / f"{name}_{seed:03}.npz") as archive:
                rows.extend(evaluate(name, seed, t, archive))
    write(root / "recall_trials.csv", rows)
    write(root / "recall_pairs.csv", list(paired(rows, seeds)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/recall"))
    run(cli.parse_args().root)
