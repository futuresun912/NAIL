"""Fit or audit v11/v12 on standard splits and label-independent image masks.

Run precision_diagnostics.py on the same root for matched-count analysis.
Independent splits also compare the shared fit with two standalone calls.
"""

import argparse
import csv
import sys
from pathlib import Path
from time import process_time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import MASKS, write
from experiments.precision_diagnostics import EXTRA, SEEDS
from experiments.recall_reuse import independent_mask
from experiments.transfer import score
from nail import fit_transfer, transfer_options
from nail.data import SIZES, load, split

METHODS = {"v11": "ranking", "v12": "precision"}


def fit(t, name, seed):
    """Share all label and feature preparation across versions and HSIC kernels."""
    args = (t.raw, t.weak, t.ox)
    kw = {"nonempty": name == "pascal07"}
    both = seed not in EXTRA
    record = {k: getattr(t, k).copy() for k in MASKS}
    cost = {"dataset": name, "seed": seed}
    single = {}

    def separate():
        for key, method in METHODS.items():
            start = process_time()
            model = fit_transfer(
                *args, transfer_options(seed=seed, **{method: True}), **kw
            )
            single[key] = (model.scores(), model.initial, model.trace)
            cost[key + "_cpu"] = process_time() - start

    # Alternate execution order and exclude data loading and verification.
    if not both and seed % 2:
        separate()
    start = process_time()
    paired = fit_transfer(
        *args,
        transfer_options(precision=True, seed=seed),
        compare_precision=True,
        both_kernels=both,
        **kw,
    )
    for key, method in METHODS.items():
        model = paired[method]["gaussian"] if both else paired[method]
        record[key] = model.scores()
        record[key + "_trace"] = model.trace
        if both:
            linear = paired[method]["linear"]
            record[key + "_linear"] = linear.scores()
            record[key + "_linear_trace"] = linear.trace
    cost["shared_cpu"] = process_time() - start
    if not both:
        if not seed % 2:
            separate()
        for key, method in METHODS.items():
            model = paired[method]
            for a, b in zip(single[key], (record[key], model.initial, model.trace)):
                np.testing.assert_array_equal(a, b, strict=True)
                if a.tobytes() != b.tobytes():
                    raise AssertionError(f"Shared {key} differs at the bit level")
        cost["separate_cpu"] = cost["v11_cpu"] + cost["v12_cpu"]
        cost["speedup"] = cost["separate_cpu"] / cost["shared_cpu"]
        cost["v12_over_v11"] = cost["v12_cpu"] / cost["v11_cpu"]
    return record, cost


def verify(t, name, seed, record):
    for k in MASKS:
        np.testing.assert_array_equal(record[k], getattr(t, k), strict=True)
    for version in METHODS:
        for kernel in ("gaussian",) if seed in EXTRA else ("gaussian", "linear"):
            key = version if kernel == "gaussian" else version + "_linear"
            p = record[key]
            trace = record[key + "_trace"]
            if p.shape != t.y.shape or not np.all((0 <= p) & (p <= 1)):
                raise ValueError("Invalid probability matrix")
            if (
                trace.ndim != 2
                or not 1 <= len(trace) <= 2
                or trace.shape[1] != 4
                or (trace[:, 2] <= 0).any()
                or not np.isfinite(trace).all()
                or (trace[:, 1] > trace[:, 0] + 1e-10).any()
            ):
                raise ValueError("Invalid descent trace")
            for task in ("hidden", "holdout"):
                yield dict(
                    dataset=name,
                    seed=seed,
                    model=version,
                    kernel=kernel,
                    task=task,
                    **score(t, p, getattr(t, task)),
                )


def run(name, root, audit=False, previous=None, refit=False):
    image = name in ("corel5k", "pascal07")
    data = load(name)
    if not audit:
        root.mkdir(parents=True, exist_ok=True)
    rows, costs = [], []
    for seed in (*SEEDS, *EXTRA) if image else SEEDS:
        t = split(data, seed, limit=2000 if image else None)
        if seed in EXTRA:
            t = independent_mask(t, seed)
        path = root / f"{name}_{seed:03}.npz"
        if not audit:
            record, cost = fit(t, name, seed)
            np.savez_compressed(path, **record)
            if seed in EXTRA:
                costs.append(cost)
            del record
        with np.load(path) as stored:
            rows.extend(verify(t, name, seed, stored))
            if previous is not None and seed <= 10:
                with np.load(previous / path.name) as old:
                    for key in (*MASKS, "v11", "v11_trace"):
                        np.testing.assert_array_equal(stored[key], old[key])
                    np.testing.assert_array_equal(stored["v11_linear"], old["linear"])
            if refit and seed in (1, 2101, 2201):
                result, _ = fit(t, name, seed)
                for key, val in result.items():
                    np.testing.assert_allclose(stored[key], val, rtol=1e-10, atol=1e-12)
                del result
                print("refit", name, seed, flush=True)
        print(name, seed, flush=True)
        del t
    output = root / f"{name}_trials.csv"
    if audit:
        with output.open(newline="") as fp:
            original = list(csv.DictReader(fp))
        if original != [{k: str(v) for k, v in row.items()} for row in rows]:
            raise ValueError(f"Metrics differ in {output}")
    else:
        write(output, rows)
        if costs:
            write(root / f"{name}_timing.csv", costs)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", nargs="+", choices=list(SIZES), default=list(SIZES))
    cli.add_argument("--root", type=Path, default=Path("runs/precision"))
    cli.add_argument(
        "--previous",
        type=Path,
        help="Optional v11 archives for a strict baseline check",
    )
    cli.add_argument(
        "--audit",
        action="store_true",
        help="Check metrics and masks without rewriting files",
    )
    cli.add_argument(
        "--refit",
        action="store_true",
        help="Also retrain the first seed of each cohort during audit",
    )
    args = cli.parse_args()
    if args.refit and not args.audit:
        cli.error("--refit requires --audit")
    with threadpool_limits(limits=1):
        for dataset in args.data:
            run(dataset, args.root, args.audit, args.previous, args.refit)
