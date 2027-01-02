"""Fit the three transfer variants on identical masks, or verify saved records.

Run this script, then rank_diagnostics.py for fixed and matched prediction
counts. The first ten seeds match the earlier release. The next ten are a
separate confirmation block. Only Pascal07 assumes a nonempty annotation.
"""

import argparse
import csv
import sys
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import MASKS, write
from experiments.rank_diagnostics import SEEDS
from experiments.rank_reuse import METHODS
from experiments.transfer import score
from nail import fit_transfer, transfer_options
from nail.data import SIZES, load, split


def fit(t, name, seed):
    models = fit_transfer(
        t.raw,
        t.weak,
        t.ox,
        transfer_options(seed=seed, ranking=True),
        nonempty=name == "pascal07",
        compare_recall=True,
        both_kernels=True,
    )
    record = {key: getattr(t, key) for key in MASKS}
    for version, method in METHODS.items():
        m = models[method]["gaussian"]
        record[version] = m.scores()
        record[version + "_trace"] = m.trace
    linear = models["ranking"]["linear"]
    record["linear"] = linear.scores()
    record["linear_trace"] = linear.trace
    return record


def verify(t, name, seed, record):
    for k in MASKS:
        np.testing.assert_array_equal(record[k], getattr(t, k))
    for key in (*METHODS, "linear"):
        p = record[key]
        trace = record[key + "_trace"]
        if p.shape != t.y.shape or not np.all((0 <= p) & (p <= 1)):
            raise ValueError("Invalid probability matrix")
        if (
            trace.ndim != 2
            or not 1 <= len(trace) <= 2
            or trace.shape[1] != 4
            or np.any(trace[:, 2] <= 0)
            or not np.isfinite(trace).all()
            or np.any(trace[:, 1] > trace[:, 0] + 1e-10)
        ):
            raise ArithmeticError("Invalid objective trace")
        for task in ("hidden", "holdout"):
            yield dict(
                dataset=name,
                seed=seed,
                task=task,
                model=key if key != "linear" else "v11",
                kernel="linear" if key == "linear" else "gaussian",
                **score(t, p, getattr(t, task)),
            )


def run(root, name, audit=False, previous=None, refit=False):
    if not audit:
        root.mkdir(parents=True, exist_ok=True)
    data = load(name)
    rows = []
    for seed in SEEDS:
        t = split(data, seed, limit=2000 if name in ("corel5k", "pascal07") else None)
        path = root / f"{name}_{seed:03}.npz"
        if not audit:
            result = fit(t, name, seed)
            np.savez_compressed(path, **result)
            del result
        with np.load(path) as record:
            rows.extend(verify(t, name, seed, record))
            if refit and seed in (1, 1901):
                model = fit(t, name, seed)
                for key, value in model.items():
                    np.testing.assert_allclose(
                        value, record[key], rtol=1e-10, atol=1e-12
                    )
                del model
                print("refit", name, seed, flush=True)
            if previous is not None and seed <= 10:
                with np.load(previous / path.name) as prior:
                    for k in (*MASKS, "v9", "v10"):
                        np.testing.assert_array_equal(record[k], prior[k])
        print(name, seed, flush=True)
        del t
    path = root / f"{name}_trials.csv"
    if audit:
        with path.open(newline="") as fp:
            old = list(csv.DictReader(fp))
        if old != [{k: str(v) for k, v in row.items()} for row in rows]:
            raise ValueError(f"Metrics differ in {path}")
    else:
        write(path, rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/ranking"))
    parser.add_argument("--data", nargs="+", choices=list(SIZES), default=list(SIZES))
    parser.add_argument(
        "--audit", action="store_true", help="Replay without fitting or writing"
    )
    parser.add_argument(
        "--previous", type=Path, help="Check seeds 1-10 against v10 NPZ files"
    )
    parser.add_argument(
        "--refit",
        action="store_true",
        help="Also reproduce both kernels on seeds 1 and 1901 during audit",
    )
    args = parser.parse_args()
    if args.refit and not args.audit:
        parser.error("--refit requires --audit")
    with threadpool_limits(limits=1):
        for dataset in args.data:
            run(args.root, dataset, args.audit, args.previous, args.refit)
