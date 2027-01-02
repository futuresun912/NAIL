"""Compare v11 with v10 and v9 on saved image scores.

For each task and scope, use > 0.5 and separately match the number of
v10 calls at that threshold, without looking at scored targets. Keep
boundary ties together and report the actual number of matched calls.
Rare Corel5k labels have at most five visible positives. Both sides of
a ranking comparison must belong to the scope being evaluated.
"""

import argparse
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.balanced_pairs import contrast
from experiments.evidence import MASKS, write
from experiments.recall_diagnostics import decisions, matched_cutoff
from nail.data import DATA, SIZES, split
from nail.metrics import metrics

MODELS = ("v9", "v10", "v11")
SEEDS = (*range(1, 11), *range(1901, 1911))
DECISIONS = ("predictions", "tp", "fp", "fn", "precision", "recall", "f1", "hs")


def pooled_ap(positive, scores):
    """AP across all scored positions, using precision at the end of each tie."""
    order = np.argsort(-scores, kind="stable")
    ranked = scores[order]
    ends = np.flatnonzero(np.r_[ranked[1:] != ranked[:-1], True])
    hits = positive[order].cumsum()[ends]
    if not hits[-1]:
        return np.nan
    return float((np.diff(hits, prepend=0) * (hits / (ends + 1))).sum() / hits[-1])


def ranking(y, scores, mask):
    """Weight mixed rows equally for AP, individual positives for strict wins."""
    target = (y > 0) & mask
    negative = mask & ~target
    count = negative.sum(1)
    i, j = np.nonzero(target & (count[:, None] > 0))
    wins = ((scores[i] < scores[i, j, None]) & negative[i]).sum(1)
    return {
        "ap": metrics(y, scores, mask)["ap"],
        "win_fraction": float((wins / count[i]).mean()) if i.size else np.nan,
        "pooled_ap": pooled_ap(target[mask], scores[mask]),
    }


def evaluate(name, seed, t, archive):
    """Yield one row per task, label scope and model on a verified split."""
    for key in MASKS:
        np.testing.assert_array_equal(archive[key], getattr(t, key))
    scores = {model: archive[model] for model in MODELS}
    for p in scores.values():
        if p.shape != t.y.shape or not np.all((p >= 0) & (p <= 1)):
            raise ValueError("Expected one probability per sample and label")
    rare = (t.weak > 0).sum(0) <= 5
    for task, mask in (("hidden", t.hidden), ("holdout", t.holdout)):
        groups = [("all", mask)]
        if name == "corel5k":
            groups.append(("rare", mask & rare))
        for scope, subset in groups:
            budget = int(np.count_nonzero(scores["v10"][subset] > 0.5))
            for model, p in scores.items():
                cut = matched_cutoff(p[subset], budget)
                matched = decisions(t.y, p, subset, cut)
                yield dict(
                    dataset=name,
                    seed=seed,
                    task=task,
                    scope=scope,
                    model=model,
                    **decisions(t.y, p, subset, 0.5),
                    **ranking(t.y, p, subset),
                    budget=budget,
                    matched_cutoff=cut,
                    **{f"matched_{key}": matched[key] for key in DECISIONS},
                )


def paired(rows, seeds):
    """v11 minus control, with lower FP/FN counted as wins."""
    groups = defaultdict(dict)
    for row in rows:
        group = groups[row["dataset"], row["task"], row["scope"]]
        key = row["seed"], row["model"]
        if key in group:
            raise ValueError("Duplicate trial")
        group[key] = row
    rng = np.random.default_rng(2023)
    main = np.asarray(seeds) <= 10
    samples = np.hstack(
        [rng.choice(np.flatnonzero(g), (10000, g.sum())) for g in (main, ~main)]
    )
    fields = ("ap", "win_fraction", "pooled_ap", *DECISIONS)
    fields += tuple(f"matched_{key}" for key in DECISIONS)
    expected = {(seed, model) for seed in seeds for model in MODELS}
    for (name, task, scope), group in sorted(groups.items()):
        if set(group) != expected:
            raise ValueError("Expected complete paired trials")
        for metric in fields:
            values = {
                model: np.array([group[seed, model][metric] for seed in seeds])
                for model in MODELS
            }
            for control in ("v10", "v9"):
                result = contrast(values["v11"], values[control], samples)
                if metric in ("fn", "fp", "matched_fn", "matched_fp"):
                    result["wins"], result["losses"] = result["losses"], result["wins"]
                yield dict(
                    dataset=name,
                    task=task,
                    scope=scope,
                    control=control,
                    metric=metric,
                    **result,
                )


def run(root):
    rows = []
    for name in ("corel5k", "pascal07"):
        # Only the view count is needed to reconstruct the observation masks.
        path = DATA / name / f"{name}_six_view.mat"
        y = loadmat(path, variable_names=["label"])["label"]
        if y.shape != SIZES[name] or not np.isin(y, [-1, 0, 1]).all():
            raise ValueError("Invalid image labels")
        data = [np.empty((len(y), 0)) for _ in range(6)], (y > 0).astype(float)
        for seed in SEEDS:
            t = split(data, seed, limit=2000)
            with np.load(root / f"{name}_{seed:03}.npz") as archive:
                rows.extend(evaluate(name, seed, t, archive))
    write(root / "rank_trials.csv", rows)
    write(root / "rank_pairs.csv", list(paired(rows, SEEDS)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/ranking"))
    run(cli.parse_args().root)
