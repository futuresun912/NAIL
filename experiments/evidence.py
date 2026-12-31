"""Evaluate the v4 extension against v3 on identical splits or replay saved scores."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import nail
from experiments.time_release import release_module
from experiments.transfer import FIELDS, score
from nail.data import SIZES, load, split

SEEDS = (*range(1, 11), *range(501, 511))
MASKS = ("ids", "train", "ox", "oy")


def evaluate(t, seed, name, old):
    """Time only preprocessing, fitting and scoring. Alternate order by seed."""
    weak = t.weak
    prior = name == "pascal07"
    archive = {k: getattr(t, k) for k in MASKS}
    archive["baseline"] = "in_tree" if old is nail else "separate"
    cases = [("v3", old, {}), ("v4", nail, {"evidence": True})]
    if seed % 2:
        cases.reverse()
    for label, module, kw in cases:
        opts = module.transfer_options(seed=seed)
        start = perf_counter()
        tic = process_time()
        model = module.fit_transfer(t.raw, weak, t.ox, opts, nonempty=prior, **kw)
        archive[label] = model.scores()
        archive[label + "_cpu"] = process_time() - tic
        archive[label + "_wall"] = perf_counter() - start
        archive[label + "_trace"] = model.trace
        if label == "v4":
            archive.update(
                start=model.initial,
                alpha=model.alpha,
                beta=model.beta,
                reliability=model.reliability,
            )
    if seed <= 10:
        archive["linear"] = nail.fit_transfer(
            t.raw,
            weak,
            t.ox,
            nail.transfer_options(seed=seed, kernel="linear"),
            nonempty=prior,
            evidence=True,
        ).scores()
    if prior:
        archive["unrestricted"] = nail.fit_transfer(
            t.raw, weak, t.ox, nail.transfer_options(seed=seed), evidence=True
        ).scores()
    return archive


def verify(t, seed, name, z, replay=False):
    """Validate the split and descent checks before computing any metrics."""
    for key in MASKS:
        np.testing.assert_array_equal(z[key], getattr(t, key))
    if t.oy[~t.train].any() or not t.ox.any(1).all():
        raise ValueError("Invalid masks")
    for label in [0, 1]:
        pool = (t.y == label) & t.train[:, None]
        np.testing.assert_array_equal((pool & t.hidden).sum(0), pool.sum(0) // 2)
    for key in ("alpha", "reliability"):
        np.testing.assert_allclose(z[key].sum(), 1.0)
        if not np.isfinite(z[key]).all() or np.any(z[key] < 0):
            raise ValueError("Invalid weight")
    np.testing.assert_allclose(np.linalg.norm(z["beta"], axis=1), 1.0)
    for version in ("v3", "v4"):
        trace = z[version + "_trace"]
        if (
            not 1 <= len(trace) <= 2
            or not np.isfinite(trace).all()
            or (trace[:, 1] > trace[:, 0] + 1e-10).any()
        ):
            raise ArithmeticError("Bad trace")
        for clock in ("cpu", "wall"):
            value = float(z[version + "_" + clock])
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Invalid timing")
    if replay:
        fresh = evaluate(t, seed, name, nail)
        for key in (
            "v3",
            "v4",
            "start",
            "linear",
            "unrestricted",
            "alpha",
            "beta",
            "reliability",
            "v4_trace",
        ):
            if key in fresh:
                np.testing.assert_allclose(z[key], fresh[key], rtol=1e-7, atol=1e-8)
    methods = ["v3", "v4", "start"]
    if seed <= 10:
        methods.append("linear")
    if name == "pascal07":
        methods.append("unrestricted")
    rows = []
    for method in methods:
        p = z[method]
        if (
            p.shape != t.y.shape
            or not np.isfinite(p).all()
            or (p < 0).any()
            or (p > 1).any()
        ):
            raise ValueError("Bad scores")
        times = {
            k: float(z[method + "_" + k]) if method in ("v3", "v4") else ""
            for k in ("cpu", "wall")
        }
        for task, mask in [("hidden", t.hidden), ("holdout", t.holdout)]:
            rows.append(
                dict(
                    dataset=name,
                    seed=seed,
                    task=task,
                    model=method,
                    baseline=str(z["baseline"]),
                    **times,
                    **score(t, p, mask),
                )
            )
    return rows


def write(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = defaultdict(list)
    if len({r["baseline"] for r in rows}) != 1:
        raise ValueError("Do not mix in-tree and separate baselines")
    for r in rows:
        suite = "main" if r["seed"] <= 10 else "confirm"
        groups[suite, r["dataset"], r["task"], r["model"]].append(r)
    results = []
    for (suite, name, task, method), group in sorted(groups.items()):
        base = groups[suite, name, task, "v3"]
        seeds = [r["seed"] for r in group]
        if seeds != [r["seed"] for r in base] or len(set(seeds)) != len(group):
            raise ValueError("Unpaired or duplicate seeds")
        out = {
            "suite": suite,
            "dataset": name,
            "task": task,
            "model": method,
            "n": len(group),
            "baseline": group[0]["baseline"],
        }
        for field in FIELDS:
            values = [r[field] for r in group]
            out[field] = mean(values)
            out[field + "_sd"] = stdev(values) if len(values) > 1 else ""
            delta = [r[field] - b[field] for r, b in zip(group, base)]
            out[field + "_delta"] = mean(delta) if method == "v4" else ""
            out[field + "_wins"] = sum(d > 0 for d in delta) if method == "v4" else ""
        for clock in ("cpu", "wall"):
            out[clock + "_median_s"] = (
                median(r[clock] for r in group) if group[0][clock] else ""
            )
            ratios = (
                [b[clock] / r[clock] for b, r in zip(base, group)]
                if method == "v4"
                else []
            )
            out[clock + "_speedup"] = median(ratios) if ratios else ""
            out[clock + "_wins"] = sum(d > 1 for d in ratios) if ratios else ""
        results.append(out)
    return results


def run(args):
    old = release_module(args.v3) if args.v3 else nail
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    all_rows = []
    for name in args.data:
        xs, y = load(name)
        dummy = [x[:, :1] for x in xs]
        for seed in args.seeds:
            replay = args.replay and seed in (1, 501)
            fitting = not (args.audit or args.replay)
            t = split(
                (xs if fitting or replay else dummy, y),
                seed,
                limit=2000 if name in ("corel5k", "pascal07") else None,
            )
            path = root / f"{name}_{seed:03}.npz"
            if fitting:
                z = evaluate(t, seed, name, old)
                if args.reference and seed <= 10:
                    with np.load(args.reference / path.name) as prev:
                        for key in MASKS:
                            np.testing.assert_array_equal(z[key], prev[key])
                        np.testing.assert_allclose(
                            z["v3"], prev["v3"], rtol=1e-7, atol=1e-8
                        )
                rows = verify(t, seed, name, z)
                np.savez_compressed(path, **z)
            else:
                with np.load(path) as z:
                    rows = verify(t, seed, name, z, replay)
            all_rows.extend(rows)
            print(name, seed, "refit" if replay else "checked", flush=True)
    write(root / "trials.csv", all_rows)
    write(root / "evidence_summary.csv", summarize(all_rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", nargs="+", choices=list(SIZES), default=list(SIZES))
    cli.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    cli.add_argument("--out", type=Path, default=Path("runs/evidence"))
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--v3", type=Path, help="Run a trusted prior checkout at 037fb93 for v3 timings"
    )
    modes.add_argument(
        "--audit", action="store_true", help="Check and rescore archives"
    )
    modes.add_argument(
        "--replay", action="store_true", help="Audit and refit seeds 1 and 501"
    )
    cli.add_argument(
        "--reference", type=Path, help="Optional v3 archive of main trials"
    )
    args = cli.parse_args()
    if len(set(args.data)) != len(args.data) or len(set(args.seeds)) != len(args.seeds):
        cli.error("Datasets and seeds must be unique")
    with threadpool_limits(limits=1):
        run(args)
