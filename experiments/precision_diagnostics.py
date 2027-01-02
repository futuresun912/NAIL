"""Compare v12 and v11 Gaussian scores with fixed and matched positive counts.

For each task and scope, match v11's calls above 0.5 without splitting
boundary ties. Rare Corel5k labels have 0–5 visible positives. Both the
ranking competitors and the call budget are restricted to the given scope.
Keep the independent-mask experiment separate from the two standard cohorts.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.balanced_pairs import contrast, index
from experiments.evidence import MASKS, write
from experiments.rank_diagnostics import DECISIONS, ranking
from experiments.recall_diagnostics import decisions, matched_cutoff
from experiments.recall_reuse import independent_mask
from nail.data import DATA, SIZES, split

SEEDS = (*range(1, 11), *range(2101, 2111))
EXTRA = tuple(range(2201, 2211))
MODELS = ("v11", "v12")
FIELDS = ("ap", "win_fraction", "pooled_ap", *DECISIONS) + tuple(
    f"matched_{key}" for key in DECISIONS
)


def evaluate(name, seed, t, archive, *, models=MODELS):
    """Check the archived mask and score each model on the same entries."""
    for key in MASKS:
        np.testing.assert_array_equal(archive[key], getattr(t, key), strict=True)
    scores = {model: archive[model] for model in models}
    for p in scores.values():
        if p.shape != t.y.shape or not np.all((p >= 0) & (p <= 1)):
            raise ValueError("Expected one probability per sample and label")
    rare = (t.weak > 0).sum(0) <= 5
    for task, mask in (("hidden", t.hidden), ("holdout", t.holdout)):
        groups = [("all", mask)]
        if name == "corel5k":
            groups.append(("rare", mask & rare))
        for scope, subset in groups:
            budget = int(np.count_nonzero(scores[models[0]][subset] > 0.5))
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


def paired(rows, seeds, *, models=MODELS):
    """Compute current minus baseline, resampling splits within each cohort."""
    records = index(rows, "dataset", "task", "scope", "model")
    groups = sorted({key[1:4] for key in records})
    expected = {(s, *g, m) for g in groups for s in seeds for m in models}
    if not records or set(records) != expected:
        raise ValueError("Expected complete paired trials")
    rng = np.random.default_rng(2023)
    main = np.asarray(seeds) <= 10
    samples = np.hstack(
        [
            rng.choice(ix, (10000, len(ix)))
            for ix in map(np.flatnonzero, (main, ~main))
            if ix.size
        ]
    )
    for group in groups:
        name, task, scope = group
        for metric in FIELDS:
            baseline, current = (
                np.array([float(records[(s, *group, m)][metric]) for s in seeds])
                for m in models
            )
            result = contrast(current, baseline, samples)
            if metric in ("fn", "fp", "matched_fn", "matched_fp"):
                result["wins"], result["losses"] = result["losses"], result["wins"]
            yield dict(
                dataset=name,
                task=task,
                scope=scope,
                control=models[0],
                metric=metric,
                **result,
            )


def run(root):
    standard, independent = [], []
    for name in ("corel5k", "pascal07"):
        # Reproducing the masks requires the number of views but no features.
        path = DATA / name / f"{name}_six_view.mat"
        y = loadmat(path, variable_names=["label"])["label"]
        if y.shape != SIZES[name] or not np.isin(y, [-1, 0, 1]).all():
            raise ValueError("Invalid image labels")
        data = [np.empty((len(y), 0)) for _ in range(6)], (y > 0).astype(float)
        for seed in (*SEEDS, *EXTRA):
            t = split(data, seed, limit=2000)
            rows = standard
            if seed in EXTRA:
                t = independent_mask(t, seed)
                rows = independent
            with np.load(root / f"{name}_{seed:03}.npz") as archive:
                rows.extend(evaluate(name, seed, t, archive))
    for prefix, rows, seeds in (
        ("precision", standard, SEEDS),
        ("independent", independent, EXTRA),
    ):
        write(root / f"{prefix}_trials.csv", rows)
        write(root / f"{prefix}_pairs.csv", list(paired(rows, seeds)))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/precision"))
    run(cli.parse_args().root)
