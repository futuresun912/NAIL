"""Measure v9 feature reuse across nested masks and check the compact ridge fit."""

import argparse
import sys
import tracemalloc
from pathlib import Path
from statistics import median
from time import process_time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import write
from nail import fit_transfer, prepare_transfer, transfer_options
from nail.data import SIZES, load, split
from nail.transfer import transfer_start


def compare(data, name, seed):
    """Include one preparation in shared CPU time, exclude split generation and I/O."""
    image = name in ("corel5k", "pascal07")
    limit = 2000 if image else None
    t = split(data, seed, limit=limit)
    dummy = [x[:, :0] for x in data[0]], data[1]
    labels = []
    for fraction in (0.1, 0.3, 0.5):
        u = split(dummy, seed, s=fraction, limit=limit)
        for key in ("ids", "ox", "train"):
            np.testing.assert_array_equal(getattr(t, key), getattr(u, key))
        labels.append(u.weak)
    options = transfer_options(calibrated=True, seed=seed)
    nonempty = name == "pascal07"
    row = {"dataset": name, "seed": seed}
    preds = {}
    for mode in ("separate", "shared") if seed % 2 else ("shared", "separate"):
        tic = process_time()
        if mode == "shared":
            cached = prepare_transfer(t.raw, t.ox, t.y.shape[1], options)
            preds[mode] = [
                cached.fit(weak, nonempty=nonempty).scores() for weak in labels
            ]
            del cached
        else:
            preds[mode] = [
                fit_transfer(t.raw, weak, t.ox, options, nonempty=nonempty).scores()
                for weak in labels
            ]
        row[mode + "_cpu"] = process_time() - tic
    np.testing.assert_array_equal(preds["shared"], preds["separate"])
    row["speedup"] = row["separate_cpu"] / row["shared_cpu"]
    row["max_abs"] = float(
        np.max(np.abs(np.subtract(preds["shared"], preds["separate"])))
    )
    del preds
    row.update(dense_peak_mib="", compact_peak_mib="", saved_pct="", warm_error="")
    if image:
        blocks = prepare_transfer(t.raw, t.ox, t.y.shape[1], options).blocks
        row.update(compare_memory(blocks, labels[-1], nonempty))
    return row


def compare_memory(blocks, weak, nonempty):
    """Trace only fusion and warm initialization after the per-view blocks exist."""
    peaks = {}
    starts = {}
    for mode in ("dense", "compact"):
        tracemalloc.start()
        try:
            prep, _ = blocks.combine(weak, sharpen=True, _compact=mode == "compact")
            starts[mode] = transfer_start(
                prep, weak, calibrated=True, nonempty=nonempty
            )
            peaks[mode] = tracemalloc.get_traced_memory()[1] / (2**20)
            del prep
        finally:
            tracemalloc.stop()
    np.testing.assert_allclose(starts["dense"], starts["compact"], rtol=0, atol=1e-12)
    return {
        "dense_peak_mib": peaks["dense"],
        "compact_peak_mib": peaks["compact"],
        "saved_pct": 100 * (1 - peaks["compact"] / peaks["dense"]),
        "warm_error": float(np.max(np.abs(starts["dense"] - starts["compact"]))),
    }


def run(root):
    root.mkdir(exist_ok=True, parents=True)
    trials = []
    rows = []
    for name in SIZES:
        data = load(name)
        group = []
        for seed in range(1, 11):
            group.append(compare(data, name, seed))
            print(name, seed, flush=True)
        trials.extend(group)
        row = {"dataset": name, "n": len(group)}
        for key in group[0]:
            if key in ("dataset", "seed"):
                continue
            aggregate = max if key in ("max_abs", "warm_error") else median
            row[key] = aggregate(x[key] for x in group) if group[0][key] != "" else ""
        rows.append(row)
    write(root / "reuse_trials.csv", trials)
    write(root / "calibrated_reuse.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/calibrated"))
    with threadpool_limits(limits=1):
        run(parser.parse_args().out)
