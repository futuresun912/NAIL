"""Check joint v9/v10 fits on a second masking protocol and measure reuse.

Hide training labels with independent Bernoulli draws. The new mask never
uses label values. Features and train/holdout membership use the same
sampler as evidence.py. Measure fitting and scoring on a single BLAS thread.
"""

import argparse
import sys
import tracemalloc
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import MASKS, write
from experiments.recall_diagnostics import evaluate
from nail import fit_transfer, prepare_transfer, transfer_options
from nail.data import load, split
from nail.transfer import transfer_start


def independent_mask(t, seed):
    """Sample observed training entries independently, ignoring their labels."""
    rng = np.random.default_rng([seed, 202310])
    return replace(t, oy=t.train[:, None] & (rng.random(t.oy.shape) < 0.5))


def allocation(blocks, weak, nonempty):
    """Compare the same v10 start with and without disposable ridge storage."""
    peaks, starts = {}, {}
    for consume in (False, True):
        tracemalloc.start()
        try:
            prep, _ = blocks.combine(weak, sharpen=True, _compact=True)
            starts[consume] = transfer_start(
                prep, weak, recall=True, nonempty=nonempty, _consume=consume
            )
            peaks[consume] = tracemalloc.get_traced_memory()[1] / 2**20
            del prep
        finally:
            tracemalloc.stop()
    np.testing.assert_array_equal(starts[False], starts[True])
    return {
        "copy_mib": peaks[False],
        "reuse_mib": peaks[True],
        "saved_pct": 100 * (1 - peaks[True] / peaks[False]),
    }


def compare(t, name, seed):
    weak = t.weak
    nonempty = name == "pascal07"
    kw = {"nonempty": nonempty}
    opts = transfer_options(seed=seed, recall=True)
    results = {}
    cost = {"dataset": name, "seed": seed}
    for mode in ("shared", "separate") if seed % 2 else ("separate", "shared"):
        tic = process_time()
        if mode == "shared":
            models = fit_transfer(t.raw, weak, t.ox, opts, compare_recall=True, **kw)
        else:
            models = {
                "calibrated": fit_transfer(
                    t.raw,
                    weak,
                    t.ox,
                    transfer_options(seed=seed, calibrated=True),
                    **kw,
                ),
                "recall": fit_transfer(t.raw, weak, t.ox, opts, **kw),
            }
        results[mode] = {k: model.scores() for k, model in models.items()}
        cost[mode + "_cpu"] = process_time() - tic
        del models
    cost["speedup"] = cost["separate_cpu"] / cost["shared_cpu"]
    for key in ("calibrated", "recall"):
        np.testing.assert_array_equal(results["shared"][key], results["separate"][key])
    blocks = prepare_transfer(t.raw, t.ox, weak.shape[1], opts).blocks
    cost.update(allocation(blocks, weak, nonempty))
    archive = {k: getattr(t, k) for k in MASKS}
    archive.update(v9=results["shared"]["calibrated"], v10=results["shared"]["recall"])
    return cost, list(evaluate(name, seed, t, archive))


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    timings, trials, summary = [], [], []
    for name in ("corel5k", "pascal07"):
        data = load(name)
        group = []
        for seed in range(1801, 1811):
            t = independent_mask(split(data, seed, limit=2000), seed)
            cost, rows = compare(t, name, seed)
            group.append(cost)
            trials.extend(rows)
            print(name, seed, flush=True)
        timings.extend(group)
        values = {
            key: median(row[key] for row in group)
            for key in group[0]
            if key not in ("dataset", "seed")
        }
        summary.append(dict(dataset=name, n=len(group), **values))
    write(root / "independent_trials.csv", trials)
    write(root / "reuse_trials.csv", timings)
    write(root / "recall_reuse.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/recall"))
    with threadpool_limits(limits=1):
        run(parser.parse_args().root)
