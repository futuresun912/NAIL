"""Corel5k linear-HSIC ablations at five levels of label missingness."""

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nail.data import load, split
from nail.metrics import metrics
from nail.model import Options, optimize
from nail.refine import fit_refined, prepare_views, refined_start


def evaluate(t, seed):
    o = Options(kernel="linear", mu=100.0, iterations=6, ridge=8.0, seed=seed)
    prep, rel = prepare_views(t.raw, t.ox, t.weak)
    warm = refined_start(prep, t.weak, o.ridge)
    for variant in ("full", "squared", "no_hsic", "uniform"):
        cfg = replace(o, variant=variant)
        if variant == "uniform":
            # Also disable alignment during construction of the ridge kernel.
            model = fit_refined(t.raw, t.weak, t.ox, cfg)
        else:
            model = optimize(
                prep, t.weak, cfg, warm, reliability=rel, residual=1.0, canonical=True
            )
        p = model.scores()
        if (model.trace[:, 1] > model.trace[:, 0] + 1.0e-10).any():
            raise ValueError("Failed descent check")
        yield dict(seed=seed, variant=variant, **metrics(t.y, p, t.hidden))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    cli.add_argument("--out", type=Path, default=Path("runs/sweep"))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    data = load("corel5k")
    for seed in args.seeds:
        results = []
        previous = None
        for rate in (10, 20, 30, 40, 50):
            t = split(data, seed, limit=2000, s=rate / 100)
            if previous is not None and np.any(previous & ~t.hidden):
                raise ValueError("Non-nested label masks")
            previous = t.hidden
            results.extend(dict(missing_pct=rate, **r) for r in evaluate(t, seed))
            print(seed, rate, flush=True)
        with (args.out / f"corel5k_{seed:02}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
