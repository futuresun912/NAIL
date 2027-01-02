"""Measure v8 with and without the exact-zero column shortcut on wide views."""

import argparse
import sys
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import write
from nail import fit_transfer, transfer_options
from nail.data import load, split


def measure(t, name, seed):
    cfg = transfer_options(context=True, seed=seed)
    weak = t.weak
    scores = {}
    times = {}
    for compact in (False, True) if seed % 2 else (True, False):
        tic = process_time()
        scores[compact] = fit_transfer(
            t.raw, weak, t.ox, cfg, nonempty=name == "pascal07", skip_empty=compact
        ).scores()
        times[compact] = process_time() - tic
    dense, reduced = scores[False], scores[True]
    # Changing the dimension of single-precision products may change
    # reduction order. Record threshold flips separately from score error.
    np.testing.assert_allclose(reduced, dense, atol=1e-5, rtol=0)
    return {
        "dataset": name,
        "seed": seed,
        "dense_cpu": times[False],
        "reduced_cpu": times[True],
        "speedup": times[False] / times[True],
        "max_abs": np.max(np.abs(reduced - dense)),
        "mismatches": np.count_nonzero((reduced > 0.5) != (dense > 0.5)),
    }


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    trials = []
    for name in ("corel5k", "pascal07"):
        data = load(name)
        for seed in range(1, 11):
            t = split(data, seed, limit=2000)
            trials.append(measure(t, name, seed))
            print(name, seed, flush=True)
    write(root / "context_bins.csv", trials)
    for name in ("corel5k", "pascal07"):
        rows = [r for r in trials if r["dataset"] == name]
        print(
            name,
            "median CPU speedup",
            median(r["speedup"] for r in rows),
            "maximum error",
            max(r["max_abs"] for r in rows),
            "decision changes",
            sum(r["mismatches"] for r in rows),
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("runs/context"))
    with threadpool_limits(limits=1):
        run(cli.parse_args().out)
