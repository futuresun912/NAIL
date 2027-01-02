"""Benchmark separate v9/v10/v11 fits against a shared fit on image data.

Hide each training label independently of its value. Alternate which fit
runs first. Time fitting and scoring on one BLAS thread, excluding masks,
validation, evaluation and file I/O. Report CPU seconds and per-split ratios.
"""

import argparse
import sys
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import MASKS, write
from experiments.rank_diagnostics import evaluate, paired
from experiments.recall_reuse import independent_mask
from nail import fit_transfer, transfer_options
from nail.data import load, split

METHODS = {"v9": "calibrated", "v10": "recall", "v11": "ranking"}
SEEDS = tuple(range(2001, 2011))


def compare(t, name, seed):
    """Verify scores, starts, traces and the split before recording a trial."""
    archive = {key: getattr(t, key).copy() for key in MASKS}
    weak = t.weak
    opts = {
        version: transfer_options(seed=seed, **{method: True})
        for version, method in METHODS.items()
    }
    nonempty = name == "pascal07"
    cost = {"dataset": name, "seed": seed}
    separate = {}
    for mode in ("shared", "separate") if seed % 2 else ("separate", "shared"):
        if mode == "shared":
            tic = process_time()
            models = fit_transfer(
                t.raw, weak, t.ox, opts["v11"], nonempty=nonempty, compare_recall=True
            )
            shared = {
                version: (models[key].scores(), models[key].initial, models[key].trace)
                for version, key in METHODS.items()
            }
            cost["shared_cpu"] = process_time() - tic
            del models
        else:
            for version, config in opts.items():
                tic = process_time()
                model = fit_transfer(t.raw, weak, t.ox, config, nonempty=nonempty)
                separate[version] = (model.scores(), model.initial, model.trace)
                cost[version + "_cpu"] = process_time() - tic
                del model
            cost["separate_cpu"] = sum(cost[v + "_cpu"] for v in METHODS)
        for key in MASKS:
            np.testing.assert_array_equal(archive[key], getattr(t, key), strict=True)
        np.testing.assert_array_equal(weak, t.weak, strict=True)

    for version in METHODS:
        for a, b in zip(shared[version], separate[version]):
            np.testing.assert_array_equal(a, b, strict=True)
            if a.tobytes() != b.tobytes():
                raise AssertionError(f"{version} output differs at the bit level")
        archive[version] = shared[version][0]
    cost["speedup"] = cost["separate_cpu"] / cost["shared_cpu"]
    cost["v11_over_v10"] = cost["v11_cpu"] / cost["v10_cpu"]
    return cost, list(evaluate(name, seed, t, archive))


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    timings, trials, summary = [], [], []
    for name in ("corel5k", "pascal07"):
        data = load(name)
        group = []
        for seed in SEEDS:
            t = independent_mask(split(data, seed, limit=2000), seed)
            cost, rows = compare(t, name, seed)
            group.append(cost)
            trials.extend(rows)
            print(name, seed, flush=True)
            del t
        del data
        timings.extend(group)
        values = {
            key: median(row[key] for row in group)
            for key in group[0]
            if key not in ("dataset", "seed")
        }
        summary.append(dict(dataset=name, n=len(group), **values))
    write(root / "independent_trials.csv", trials)
    write(root / "independent_pairs.csv", list(paired(trials, SEEDS)))
    write(root / "reuse_trials.csv", timings)
    write(root / "rank_reuse.csv", summary)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/ranking"))
    with threadpool_limits(limits=1):
        run(parser.parse_args().root)
