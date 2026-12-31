"""Recreate development comparisons using only a subset of observed labels."""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nail.data import SIZES, load, split
from nail.metrics import metrics
from nail.model import optimize
from nail.refine import (
    assoc,
    conditional,
    feature_residual,
    prepare_views,
    refined_options,
    refined_start,
)


def candidates(prep, weak, w, seed):
    for ridge in (1.0, 3.0, 8.0):
        f, pr = feature_residual(prep, weak, ridge)
        yield f"feature/{ridge}", pr + f
        for sub in (0.0, 0.5, 1.0):
            for shrink, reg in [(6.0, 0.25)] + (
                [(2.0, 0.0), (4.0, 0.05), (8.0, 0.1), (18.0, 0.0)]
                if len(pr) >= 50
                else []
            ):
                a = assoc(weak, f, shrink, reg, sub)
                yield f"assoc/{ridge}/{sub}/{shrink}/{reg}", pr + f + a
            if len(pr) < 50:
                for eta in (0.1, 0.4):
                    c = conditional(weak, f, eta, sub)
                    yield f"conditional/{ridge}/{sub}/{eta}", pr + f + c
    warm = refined_start(prep, weak)
    yield "warm", warm
    for wt in (0.0, 0.5, 1.0):
        for mu in (1.0, 100.0):
            o = refined_options(kernel="linear", mu=mu, seed=seed)
            model = optimize(
                prep, weak, o, warm, reliability=w, residual=wt, canonical=True
            )
            yield f"linear/{wt}/{mu}", model.scores()


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", nargs="+", choices=list(SIZES), default=list(SIZES))
    cli.add_argument("--out", type=Path, default=Path("runs/pilot.csv"))
    a = cli.parse_args()
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with a.out.open("w", newline="") as fp:
        writer = csv.DictWriter(
            fp,
            fieldnames=[
                "dataset",
                "seed",
                "candidate",
                "hs",
                "ap",
                "rs",
                "auc",
                "entries",
                "mixed",
                "mse",
            ],
        )
        writer.writeheader()
        for name in a.data:
            data = load(name)
            for seed in (1, 2, 3):
                t = split(
                    data, seed, limit=2000 if name in ("corel5k", "pascal07") else None
                )
                truth = t.weak
                val = (
                    np.random.default_rng(12300 + seed).random(truth.shape) < 0.30
                ) & t.oy
                weak = np.where(val, np.nan, truth)
                prep, w = prepare_views(t.raw, t.ox, weak)
                for key, q in candidates(prep, weak, w, seed):
                    scores = metrics(truth, q, val)
                    writer.writerow(
                        dict(
                            dataset=name,
                            seed=seed,
                            candidate=key,
                            **scores,
                            mse=np.mean((q[val] - truth[val]) ** 2),
                        )
                    )
                print(name, seed, flush=True)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
