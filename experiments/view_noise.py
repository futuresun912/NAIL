"""Paired stress test with a misaligned 1,000-dimensional image view."""

import argparse
import sys
from pathlib import Path
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import defaults, write
from experiments.transfer import FIELDS, score
from nail import fit_transfer, transfer_options
from nail.data import load, split


def permute_observed(xs, ox, v, seed):
    """One cycle on observed rows only. No sample retains its descriptor index."""
    rows = np.flatnonzero(ox[:, v])
    if len(rows) < 2:
        raise ValueError("Need two observed rows to break alignment")
    order = np.random.default_rng(20000 + seed).permutation(rows)
    shuffled = list(xs)
    shuffled[v] = xs[v].copy()
    shuffled[v][order] = xs[v][np.roll(order, 1)]
    return shuffled


def compare(t, name, seed):
    (v,) = [j for j, x in enumerate(t.raw) if x.shape[1] == 1000]
    weak = t.weak
    for condition, xs in (
        ("clean", t.raw),
        ("shuffled", permute_observed(t.raw, t.ox, v, seed)),
    ):
        for label in ("v7", "v8", "uniform", "squared", "bce"):
            opts = transfer_options(
                seed=seed,
                support=label == "v7",
                context=label != "v7",
                variant="full" if label in ("v7", "v8") else label,
            )
            model = fit_transfer(xs, weak, t.ox, opts, nonempty=name == "pascal07")
            if not np.isfinite(model.trace).all() or np.any(
                model.trace[:, 1] > model.trace[:, 0] + 1e-10
            ):
                raise ValueError("Invalid optimization trace")
            yield dict(
                dataset=name,
                seed=seed,
                condition=condition,
                model=label,
                reliability=model.reliability[v],
                alpha=model.alpha[v],
                **score(t, model.scores(), t.hidden),
            )


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    trials = []
    summary = []
    for name in ("corel5k", "pascal07"):
        data = load(name)
        for seed in defaults(context=True):
            if seed <= 10:
                continue
            t = split(data, seed, limit=2000)
            trials.extend(compare(t, name, seed))
            print(name, seed, flush=True)
        for label in ("v7", "v8", "uniform", "squared", "bce"):
            for condition in ("clean", "shuffled"):
                rows = [
                    r
                    for r in trials
                    if r["dataset"] == name
                    and r["model"] == label
                    and r["condition"] == condition
                ]
                summary.append(
                    dict(
                        dataset=name,
                        model=label,
                        condition=condition,
                        n=len(rows),
                        **{
                            key: mean(r[key] for r in rows)
                            for key in ("reliability", "alpha", *FIELDS)
                        },
                    )
                )
    write(root / "view_noise_trials.csv", trials)
    write(root / "context_noise.csv", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("runs/context"))
    with threadpool_limits(limits=1):
        run(cli.parse_args().out)
