"""Compare consecutive NAIL releases on identical splits (v4–v10)."""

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


def method_name(
    joint=False,
    balanced=False,
    support=False,
    context=False,
    calibrated=False,
    recall=False,
):
    if recall:
        return "recall"
    if calibrated:
        return "calibrated"
    if context:
        return "context"
    if support:
        return "support"
    return "balanced" if balanced else ("joint" if joint else "evidence")


def versions(
    joint=False,
    balanced=False,
    support=False,
    context=False,
    calibrated=False,
    recall=False,
):
    if recall:
        return "v9", "v10"
    if calibrated:
        return "v8", "v9"
    if context:
        return "v7", "v8"
    if support:
        return "v6", "v7"
    if balanced:
        return "v5", "v6"
    return ("v4", "v5") if joint else ("v3", "v4")


def first_confirmation(
    joint, balanced, support=False, context=False, calibrated=False, recall=False
):
    if recall:
        return 1701
    if calibrated:
        return 1501
    if context:
        return 1301
    if support:
        return 1101
    return 901 if balanced else (701 if joint else 501)


def defaults(
    joint=False,
    balanced=False,
    support=False,
    context=False,
    calibrated=False,
    recall=False,
):
    first = first_confirmation(joint, balanced, support, context, calibrated, recall)
    return (*range(1, 11), *range(first, first + 10))


MASKS = ("ids", "train", "ox", "oy")


def shares_start(version, labels):
    """Releases whose initialization must match the preceding version."""
    return (
        version == "v5"
        or (version == "v7" and not 16 < labels <= 32)
        or (version in ("v8", "v9", "v10") and labels <= 16)
    )


def evaluate(
    t,
    seed,
    name,
    old,
    joint=False,
    balanced=False,
    support=False,
    context=False,
    calibrated=False,
    recall=False,
):
    """Time only preprocessing, fitting and scoring. Alternate order by seed."""
    weak = t.weak
    prior = name == "pascal07"
    archive = {k: getattr(t, k) for k in MASKS}
    archive["baseline"] = "in_tree" if old is nail else "separate"
    base, current = versions(joint, balanced, support, context, calibrated, recall)
    cases = [(base, old), (current, nail)]
    # A separate checkout only accepts options available in its own release.
    settings = {
        "v5": {"joint": True},
        "v6": {"balanced": True},
        "v7": {"support": True},
        "v8": {"context": True},
        "v9": {"calibrated": True},
        "v10": {"recall": True},
    }
    starts = {}
    if seed % 2:
        cases.reverse()
    for label, module in cases:
        kw = {} if label == "v3" else {"evidence": True}
        opts = module.transfer_options(seed=seed, **settings.get(label, {}))
        start = perf_counter()
        tic = process_time()
        model = module.fit_transfer(t.raw, weak, t.ox, opts, nonempty=prior, **kw)
        archive[label] = model.scores()
        archive[label + "_cpu"] = process_time() - tic
        archive[label + "_wall"] = perf_counter() - start
        archive[label + "_trace"] = model.trace
        starts[label] = model.initial
        if label == current:
            archive.update(
                start=model.initial,
                alpha=model.alpha,
                beta=model.beta,
                reliability=model.reliability,
            )
    if shares_start(current, weak.shape[1]):
        np.testing.assert_allclose(starts[base], starts[current], rtol=1e-7, atol=1e-8)
    if seed <= 10:
        archive["linear"] = nail.fit_transfer(
            t.raw,
            weak,
            t.ox,
            nail.transfer_options(
                seed=seed, kernel="linear", **settings.get(current, {})
            ),
            nonempty=prior,
            evidence=True,
        ).scores()
    if prior:
        archive["unrestricted"] = nail.fit_transfer(
            t.raw,
            weak,
            t.ox,
            nail.transfer_options(seed=seed, **settings.get(current, {})),
            evidence=True,
        ).scores()
    return archive


def verify(
    t,
    seed,
    name,
    z,
    replay=False,
    *,
    joint=False,
    balanced=False,
    support=False,
    context=False,
    calibrated=False,
    recall=False,
):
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
    pair = versions(joint, balanced, support, context, calibrated, recall)
    for version in pair:
        trace = z[version + "_trace"]
        if (
            trace.ndim != 2
            or trace.shape[1] != 4
            or not 1 <= len(trace) <= 2
            or (trace[:, 2] <= 0).any()
            or not np.isfinite(trace).all()
            or (trace[:, 1] > trace[:, 0] + 1e-10).any()
        ):
            raise ArithmeticError("Bad trace")
        for clock in ("cpu", "wall"):
            value = float(z[version + "_" + clock])
            if not np.isfinite(value) or value <= 0:
                raise ValueError("Invalid timing")
    if replay:
        fresh = evaluate(
            t, seed, name, nail, joint, balanced, support, context, calibrated, recall
        )
        for key in (
            *pair,
            "start",
            "linear",
            "unrestricted",
            "alpha",
            "beta",
            "reliability",
            *(key + "_trace" for key in pair),
        ):
            if key in fresh:
                np.testing.assert_allclose(z[key], fresh[key], rtol=1e-7, atol=1e-8)
    methods = [*pair, "start"]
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
            k: float(z[method + "_" + k]) if method in pair else ""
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


def summarize(
    rows,
    joint=False,
    balanced=False,
    support=False,
    context=False,
    calibrated=False,
    recall=False,
):
    previous, current = versions(joint, balanced, support, context, calibrated, recall)
    groups = defaultdict(list)
    if len({r["baseline"] for r in rows}) != 1:
        raise ValueError("Do not mix in-tree and separate baselines")
    for r in rows:
        suite = "main" if r["seed"] <= 10 else "confirm"
        groups[suite, r["dataset"], r["task"], r["model"]].append(r)
    results = []
    for (suite, name, task, method), group in sorted(groups.items()):
        base = groups[suite, name, task, previous]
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
            out[field + "_delta"] = mean(delta) if method == current else ""
            out[field + "_wins"] = (
                sum(d > 0 for d in delta) if method == current else ""
            )
        for clock in ("cpu", "wall"):
            out[clock + "_median_s"] = (
                median(r[clock] for r in group) if group[0][clock] else ""
            )
            ratios = (
                [b[clock] / r[clock] for b, r in zip(base, group)]
                if method == current
                else []
            )
            out[clock + "_speedup"] = median(ratios) if ratios else ""
            out[clock + "_wins"] = sum(d > 1 for d in ratios) if ratios else ""
        results.append(out)
    return results


def run(args):
    joint, balanced, support = args.joint, args.balanced, args.support
    context = getattr(args, "context", False)
    recall = getattr(args, "recall", False)
    calibrated = getattr(args, "calibrated", False)
    base, current = versions(joint, balanced, support, context, calibrated, recall)
    refit = (
        1,
        first_confirmation(joint, balanced, support, context, calibrated, recall),
    )
    old = release_module(args.baseline) if args.baseline else nail
    root = args.out
    root.mkdir(exist_ok=True, parents=True)
    all_rows = []
    for name in args.data:
        xs, y = load(name)
        dummy = [x[:, :1] for x in xs]
        for seed in args.seeds:
            replay = args.replay and seed in refit
            fitting = not (args.audit or args.replay)
            t = split(
                (xs if fitting or replay else dummy, y),
                seed,
                limit=2000 if name in ("corel5k", "pascal07") else None,
            )
            path = root / f"{name}_{seed:03}.npz"
            if fitting:
                z = evaluate(
                    t,
                    seed,
                    name,
                    old,
                    joint,
                    balanced,
                    support,
                    context,
                    calibrated,
                    recall,
                )
                if args.reference and seed <= 10:
                    with np.load(args.reference / path.name) as prev:
                        for key in MASKS:
                            np.testing.assert_array_equal(z[key], prev[key])
                        same_start = shares_start(current, t.y.shape[1])
                        for key in (base, "start") if same_start else (base,):
                            np.testing.assert_allclose(
                                z[key], prev[key], rtol=1e-7, atol=1e-8
                            )
                rows = verify(
                    t,
                    seed,
                    name,
                    z,
                    joint=joint,
                    balanced=balanced,
                    support=support,
                    context=context,
                    calibrated=calibrated,
                    recall=recall,
                )
                np.savez_compressed(path, **z)
            else:
                with np.load(path) as z:
                    rows = verify(
                        t,
                        seed,
                        name,
                        z,
                        replay,
                        joint=joint,
                        balanced=balanced,
                        support=support,
                        context=context,
                        calibrated=calibrated,
                        recall=recall,
                    )
            all_rows.extend(rows)
            print(name, seed, "refit" if replay else "checked", flush=True)
    write(root / "trials.csv", all_rows)
    write(
        root
        / f"{method_name(joint, balanced, support, context, calibrated, recall)}_summary.csv",
        summarize(all_rows, joint, balanced, support, context, calibrated, recall),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", nargs="+", choices=list(SIZES), default=list(SIZES))
    cli.add_argument("--seeds", nargs="+", type=int)
    cli.add_argument("--out", type=Path)
    releases = cli.add_mutually_exclusive_group()
    releases.add_argument(
        "--recall",
        action="store_true",
        help="Compare v10 with v9 on seeds 1–10 and 1701–1710",
    )
    releases.add_argument(
        "--calibrated",
        action="store_true",
        help="Compare v9 with v8 on seeds 1–10 and 1501–1510",
    )
    releases.add_argument(
        "--context",
        action="store_true",
        help="Compare v8 with v7 on seeds 1–10 and 1301–1310",
    )
    releases.add_argument(
        "--support",
        action="store_true",
        help="Compare v7 with v6 on seeds 1–10 and 1101–1110",
    )
    releases.add_argument(
        "--balanced",
        action="store_true",
        help="Compare v6 against v5 (seeds 1–10 and 901–910)",
    )
    releases.add_argument(
        "--joint",
        action="store_true",
        help="Compare v5 against v4 (seeds 1–10 and 701–710)",
    )
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--v9", type=Path, help="Trusted v9 checkout at 0f71576 for --recall"
    )
    modes.add_argument(
        "--v8", type=Path, help="Trusted v8 checkout at 0ed9c4c for --calibrated"
    )
    modes.add_argument(
        "--v7", type=Path, help="Trusted v7 checkout at ba51bfa for --context"
    )
    modes.add_argument(
        "--v6", type=Path, help="Trusted v6 checkout at e8635cf for --support"
    )
    modes.add_argument(
        "--v5", type=Path, help="Use a trusted v5 checkout at 1807e67 with --balanced"
    )
    modes.add_argument(
        "--v4", type=Path, help="Use a trusted v4 checkout at c5d4f38 with --joint"
    )
    modes.add_argument(
        "--v3", type=Path, help="Run a trusted prior checkout at 037fb93 for v3 timings"
    )
    modes.add_argument(
        "--audit", action="store_true", help="Check and rescore archives"
    )
    modes.add_argument(
        "--replay",
        action="store_true",
        help="Audit and refit the first seed of each default suite",
    )
    cli.add_argument(
        "--reference", type=Path, help="Optional baseline archive of main trials"
    )
    args = cli.parse_args()
    flags = (
        args.joint,
        args.balanced,
        args.support,
        args.context,
        args.calibrated,
        args.recall,
    )
    base, _ = versions(*flags)
    args.baseline = getattr(args, base)
    if (
        args.v3 or args.v4 or args.v5 or args.v6 or args.v7 or args.v8 or args.v9
    ) and not args.baseline:
        cli.error(f"This comparison requires --{base} when using a separate baseline")
    args.seeds = args.seeds or defaults(*flags)
    args.out = args.out or Path("runs") / method_name(*flags)
    if len(set(args.data)) != len(args.data) or len(set(args.seeds)) != len(args.seeds):
        cli.error("Datasets and seeds must be unique")
    with threadpool_limits(limits=1):
        run(args)
