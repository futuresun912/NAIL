"""Fit and audit v13 against v12 on identical masks, with single-fit timings.

Seeds 1-10 reproduce the main comparison. Seeds 2301-2310 are new standard
splits. Image-only seeds 2401-2410 use label-independent Bernoulli masks.
Each model runs separately. Alternate the order within each cohort.
"""

import argparse
import csv
import sys
from math import isclose, isfinite
from pathlib import Path
from time import process_time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import MASKS, write
from experiments.precision_diagnostics import evaluate, paired
from experiments.recall_reuse import independent_mask
from experiments.transfer import score
from nail import cardinality_scores, fit_transfer, transfer_options
from nail.data import SIZES, load, split

MAIN = tuple(range(1, 11))
FRESH = tuple(range(2301, 2311))
EXTRA = tuple(range(2401, 2411))
MODELS = ("v12", "v13")
IMAGES = ("corel5k", "pascal07")


def fit(t, name, seed):
    weak = t.weak
    record = {k: getattr(t, k).copy() for k in MASKS}
    kernels = seed not in EXTRA
    order = MODELS if seed % 2 else MODELS[::-1]
    cost = {
        "dataset": name,
        "seed": seed,
        "first": order[0],
        "kernels": 2 if kernels else 1,
    }
    for version in order:
        opts = transfer_options(
            seed=seed, precision=version == "v12", cardinality=version == "v13"
        )
        start = process_time()
        models = fit_transfer(
            t.raw, weak, t.ox, opts, nonempty=name == "pascal07", both_kernels=kernels
        )
        entries = models.items() if kernels else [("gaussian", models)]
        for kernel, model in entries:
            key = version if kernel == "gaussian" else version + "_linear"
            record[key] = model.scores()
            record[key + "_trace"] = model.trace
        cost[version + "_cpu"] = process_time() - start
        del model, entries, models
    cost["speedup"] = cost["v12_cpu"] / cost["v13_cpu"]
    return record, cost


def compare_previous(record, previous):
    for key in (*MASKS, "v12", "v12_trace", "v12_linear", "v12_linear_trace"):
        np.testing.assert_array_equal(record[key], previous[key], strict=True)


def verify(t, name, seed, record):
    for key in MASKS:
        np.testing.assert_array_equal(record[key], getattr(t, key), strict=True)
    for kernel in ("gaussian",) if seed in EXTRA else ("gaussian", "linear"):
        baseline = None
        for version in MODELS:
            key = version if kernel == "gaussian" else version + "_linear"
            p, trace = record[key], record[key + "_trace"]
            if p.shape != t.y.shape or not np.all((p >= 0) & (p <= 1)):
                raise ValueError("Invalid score matrix")
            if (
                trace.shape not in ((1, 4), (2, 4))
                or not np.isfinite(trace).all()
                or np.any(trace[:, 2] <= 0)
                or np.any(trace[:, 1] > trace[:, 0] + 1e-10)
            ):
                raise ValueError("Invalid optimization trace")
            if baseline is None:
                baseline = p, trace
            else:
                # None of the v13 score corrections may affect an observed
                # label. Fused kernel centering can change the last bits.
                subset = t.oy if name in IMAGES else np.s_[:]
                np.testing.assert_allclose(
                    p[subset], baseline[0][subset], rtol=1e-8, atol=1e-10
                )
                np.testing.assert_allclose(trace, baseline[1], rtol=1e-8, atol=1e-10)
            for task in ("hidden", "holdout"):
                yield dict(
                    dataset=name,
                    seed=seed,
                    model=version,
                    kernel=kernel,
                    task=task,
                    **score(t, p, getattr(t, task)),
                )


def verify_cached(t, name, seed, record):
    """Time only the score conversion. Saved v12 predictions are required."""
    weak = t.weak
    for suffix in ("",) if seed in EXTRA else ("", "_linear"):
        base = record["v12" + suffix]
        ref = record["v13" + suffix]
        start = process_time()
        scores = cardinality_scores(base, weak, nonempty=name == "pascal07")
        elapsed = process_time() - start
        np.testing.assert_allclose(scores, ref, rtol=1e-8, atol=1e-10)
        np.testing.assert_array_equal(scores > 0.5, ref > 0.5)
        kernel = "linear" if suffix else "gaussian"
        print(
            "cached",
            name,
            seed,
            kernel,
            elapsed,
            float(np.max(np.abs(scores - ref))),
            flush=True,
        )


def check_times(rows, name, seeds):
    if len(rows) != len(seeds):
        raise ValueError("Missing timing rows")
    for row, seed in zip(rows, seeds):
        old, new, ratio = (float(row[k]) for k in ("v12_cpu", "v13_cpu", "speedup"))
        if (
            row["dataset"] != name
            or int(row["seed"]) != seed
            or row["first"] != ("v12" if seed % 2 else "v13")
            or int(row["kernels"]) != (1 if seed in EXTRA else 2)
            or not all(isfinite(x) and x > 0 for x in (old, new, ratio))
            or not isclose(old / new, ratio, rel_tol=1e-12)
        ):
            raise ValueError("Invalid timing row")


def read(path):
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def table(path, rows, audit):
    if audit:
        if read(path) != [{k: str(v) for k, v in row.items()} for row in rows]:
            raise ValueError(f"Metrics differ in {path}")
    else:
        write(path, rows)


def run(name, root, *, audit=False, refit=False, previous=None):
    if refit and not audit:
        raise ValueError("Use refit with audit")
    if not audit:
        root.mkdir(parents=True, exist_ok=True)
    data = load(name)
    image = name in IMAGES
    seeds = MAIN + FRESH + (EXTRA if image else ())
    trials, costs = [], []
    groups = {"standard": [], "independent": []}
    for seed in seeds:
        t = split(data, seed, limit=2000 if image else None)
        if seed in EXTRA:
            t = independent_mask(t, seed)
        file = root / f"{name}_{seed:03}.npz"
        if not audit:
            result, cost = fit(t, name, seed)
            np.savez_compressed(file, **result)
            costs.append(cost)
            del result
        with np.load(file) as archive:
            record = dict(archive)
        if previous is not None and seed in MAIN:
            with np.load(previous / file.name) as old:
                compare_previous(record, old)
        trials.extend(verify(t, name, seed, record))
        if audit:
            verify_cached(t, name, seed, record)
        if image:
            group = groups["independent" if seed in EXTRA else "standard"]
            group.extend(evaluate(name, seed, t, record, models=MODELS))
        if refit and seed in (MAIN[0], FRESH[0], EXTRA[0]):
            result, _ = fit(t, name, seed)
            for key, x in result.items():
                np.testing.assert_allclose(record[key], x, rtol=1e-10, atol=1e-12)
            print("refit", name, seed, flush=True)
            del result
        del t, record
        print(name, seed, flush=True)
    path = root / f"{name}_timing.csv"
    if audit:
        costs = read(path)
    check_times(costs, name, seeds)
    if not audit:
        write(path, costs)
    table(root / f"{name}_trials.csv", trials, audit)
    if image:
        for label, rows in groups.items():
            cohort = EXTRA if label == "independent" else MAIN + FRESH
            contrasts = list(paired(rows, cohort, models=MODELS))
            table(root / f"{name}_{label}.csv", rows, audit)
            table(root / f"{name}_{label}_pairs.csv", contrasts, audit)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", nargs="+", choices=list(SIZES), default=list(SIZES))
    cli.add_argument("--root", type=Path, default=Path("runs/cardinality"))
    cli.add_argument(
        "--audit", action="store_true", help="Rescore saved trials and check all CSVs"
    )
    cli.add_argument(
        "--refit", action="store_true", help="Also retrain each cohort's first split"
    )
    cli.add_argument(
        "--previous", type=Path, help="Optional v12 runs/precision archive"
    )
    args = cli.parse_args()
    if args.refit and not args.audit:
        cli.error("--refit requires --audit")
    with threadpool_limits(limits=1):
        for name in args.data:
            run(
                name,
                args.root,
                audit=args.audit,
                refit=args.refit,
                previous=args.previous,
            )
