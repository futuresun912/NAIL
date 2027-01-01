"""Compare peak allocations for the dense and compact Schur paths."""

import argparse
import sys
import tracemalloc
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import write
from nail import optimize, transfer_options
from nail.data import load, split
from nail.refine import prepare_views
from nail.transfer import transfer_start


def measure(t, seed, compact):
    weak = t.weak
    options = transfer_options(seed=seed, support=True)
    tracemalloc.start()
    try:
        prep, rel = prepare_views(t.raw, t.ox, weak, sharpen=True, _compact=compact)
        warm = transfer_start(prep, weak, options.ridge, support=True)
        model = optimize(
            prep,
            weak,
            options,
            warm,
            reliability=rel,
            residual=1.0,
            canonical=True,
        )
        scores = model.scores()
        return scores, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def audit():
    for dataset in ("emotions", "yeast"):
        data = load(dataset)
        for seed in range(1, 11):
            t = split(data, seed)
            pair = {
                compact: measure(t, seed, compact)
                for compact in ((False, True) if seed % 2 else (True, False))
            }
            a, dense = pair[False]
            b, compact = pair[True]
            np.testing.assert_array_equal(a, b)
            yield {
                "dataset": dataset,
                "seed": seed,
                "dense_peak_bytes": dense,
                "compact_peak_bytes": compact,
                "fraction_saved": 1 - compact / dense,
                "max_abs": np.max(np.abs(a - b)),
            }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--out", type=Path, default=Path("runs/support/support_memory.csv")
    )
    args = cli.parse_args()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with threadpool_limits(limits=1):
        write(args.out, list(audit()))
