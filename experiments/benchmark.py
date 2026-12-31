"""Time complete fits at release defaults and at equal iteration budgets."""

import argparse
import csv
import sys
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nail import Options, fit, fit_refined, refined_options
from nail.data import SIZES, load, split
from nail.metrics import metrics


def run(name, seed, t, ref=None):
    weak = t.weak
    cases = [
        ("v1", fit, Options(seed=seed)),
        ("v1_6", fit, Options(seed=seed, iterations=6)),
        ("v2", fit_refined, refined_options(seed=seed)),
    ]
    # Rotate and reverse order to avoid giving one estimator the cold run.
    if seed % 2:
        cases.reverse()
    cut = seed % 3
    for method, fn, opts in cases[cut:] + cases[:cut]:
        start = perf_counter()
        c = process_time()
        m = fn(t.raw, weak, t.ox, opts)
        p = m.scores()
        cpu = process_time() - c
        wall = perf_counter() - start
        if ref and method != "v1_6":
            with np.load(ref / f"{name}_{seed:02}.npz") as z:
                for key in ["ids", "ox", "oy", "train"]:
                    np.testing.assert_array_equal(z[key], getattr(t, key))
                np.testing.assert_allclose(p, z[method], rtol=1e-7, atol=1e-8)
        yield dict(
            dataset=name,
            seed=seed,
            method=method,
            cpu=cpu,
            wall=wall,
            iterations=len(m.trace),
            **metrics(t.y, p, t.hidden),
        )
        del p, m


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", nargs="+", choices=list(SIZES), default=list(SIZES))
    cli.add_argument("--seeds", type=int, nargs="+", default=list(range(101, 111)))
    cli.add_argument(
        "--reference", type=Path, help="Optional directory with paired NPZ files"
    )
    cli.add_argument("--out", type=Path, default=Path("runs/benchmark"))
    a = cli.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.data:
        data = load(name)
        results = []
        for seed in a.seeds:
            t = split(
                data, seed, limit=2000 if name in ("corel5k", "pascal07") else None
            )
            results.extend(run(name, seed, t, a.reference))
            print(name, seed, flush=True)
        with (a.out / f"{name}.csv").open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(results[0]))
            w.writeheader()
            w.writerows(results)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
