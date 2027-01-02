"""Corel5k linear-HSIC ablations at five levels of label missingness.

Use --evidence for v4, --joint for v5, --balanced for v6, --support for v7
or --context for v8. Each reports the mean and sample deviation.
Deltas and strict wins compare full against that variant.
"""

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean, stdev

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import method_name
from experiments.frequency import by_support
from experiments.transfer import FIELDS, score
from nail.data import load, split
from nail.metrics import metrics
from nail.model import Options, optimize
from nail.refine import fit_refined, prepare_blocks, prepare_views, refined_start
from nail.transfer import transfer_options, transfer_start

RATES = (10, 20, 30, 40, 50)
VARIANTS = ("full", "squared", "no_hsic", "bce", "uniform")
CONTROLS = ("v4", "no_bias_scaling", "no_head_scaling")


def variants(joint, balanced=False, support=False, context=False):
    # Compute the nonadaptive kernel last.
    if context:
        return (
            *VARIANTS[:-1],
            "uncapped",
            "squared_uncapped",
            "v7",
            "v7_update",
            "v7_start",
            "uniform",
        )
    if support:
        return (
            *VARIANTS[:-1],
            "constant_bias",
            "constant_head",
            "uncapped",
            "squared_uncapped",
            "v6",
            "v6_squared",
            "uniform",
        )
    if balanced:
        return (
            *VARIANTS[:-1],
            "uncapped",
            "squared_uncapped",
            "v5",
            "v5_squared",
            "uniform",
        )
    return (*VARIANTS[:-1], *CONTROLS, "uniform") if joint else VARIANTS


def evaluate(t, seed):
    o = Options(kernel="linear", mu=100.0, iterations=6, ridge=8.0, seed=seed)
    prep, rel = prepare_views(t.raw, t.ox, t.weak)
    warm = refined_start(prep, t.weak, o.ridge)
    for variant in ("full", "squared", "no_hsic", "uniform"):
        cfg = replace(o, variant=variant)
        if variant == "uniform":
            # Also disable alignment during construction of the ridge kernel.
            model = fit_refined(t.raw, t.weak, t.ox, cfg)
        else:
            model = optimize(
                prep, t.weak, cfg, warm, reliability=rel, residual=1.0, canonical=True
            )
        p = model.scores()
        if (model.trace[:, 1] > model.trace[:, 0] + 1.0e-10).any():
            raise ValueError("Failed descent check")
        yield dict(seed=seed, variant=variant, **metrics(t.y, p, t.hidden))


def evaluate_evidence(
    t, seed, blocks, joint=False, balanced=False, support=False, context=False
):
    weak, mask = t.weak, t.hidden
    controls = {
        "v4": "full",
        "v5": "full",
        "v5_squared": "squared",
        "uncapped": "full",
        "squared_uncapped": "squared",
    }
    if context:
        if weak.shape[1] <= 32:
            raise ValueError("The v8 sweep requires more than 32 labels")
        controls = {"v7": "full", "v7_update": "full", "v7_start": "full"}
    elif support:
        # The two releases share exactly the same Corel5k warm start.
        if weak.shape[1] <= 32:
            raise ValueError("The v7 sweep requires more than 32 labels")
        controls = {"v6": "full", "v6_squared": "squared"}

    def record(label, p):
        row = dict(seed=seed, variant=label, **score(t, p, mask))
        if support or context:
            rare = next(
                (g for g in by_support(weak, t.y, p, mask) if g["support"] == "0-5"), {}
            )
            for metric in ("win_fraction", "recall", "f1"):
                row["rare_" + metric] = rare.get(metric, "")
        return row

    starts = {}
    initials = {}
    for variant in variants(joint, balanced, support, context):
        if context:
            # Cross the two initializers with both update rules. The unchanged
            # v7 optimizer must receive support=True and context=False.
            old_update = variant in ("v7", "v7_update")
            cfg = transfer_options(
                seed=seed,
                kernel="linear",
                variant=controls.get(variant, variant),
                support=old_update,
                context=not old_update,
            )
            start = "v7" if variant in ("v7", "v7_start") else "full"
        else:
            cfg = transfer_options(
                seed=seed,
                kernel="linear",
                variant=controls.get(variant, variant),
                joint=(joint or balanced) and variant != "v4",
                balanced=support or (balanced and variant not in controls),
                support=support and variant not in controls,
            )
            start = "v5" if variant in ("v5", "v5_squared") else "full"
        if variant in ("full", "uniform"):
            prep, rel = blocks.combine(
                weak, adaptive=variant != "uniform", sharpen=True
            )
            start = variant
        if start not in starts:
            flags = (
                {"support": start == "v7", "context": start != "v7"}
                if context
                else {"balanced": balanced and start != "v5", "support": support}
            )
            starts[start] = transfer_start(
                prep, weak, cfg.ridge, evidence=True, **flags
            )
        warm = starts[start]
        model = optimize(
            prep, weak, cfg, warm, reliability=rel, residual=1.0, canonical=True
        )
        if (
            not np.isfinite(model.trace).all()
            or (model.trace[:, 1] > model.trace[:, 0] + 1.0e-10).any()
        ):
            raise ValueError("Failed descent check")
        if variant == start:
            initials[start] = model.initial
        else:
            np.testing.assert_array_equal(model.initial, initials[start])
        yield record(variant, model.scores())
        if variant == "full":
            yield record("start", model.initial)


def summarize(rows, seeds, joint=False, balanced=False, support=False, context=False):
    by_key = {(r["missing_pct"], r["variant"], r["seed"]): r for r in rows}
    methods = (*variants(joint, balanced, support, context), "start")
    expected = {(r, v, s) for r in RATES for v in methods for s in seeds}
    if len(by_key) != len(rows) or set(by_key) != expected:
        raise ValueError("Incomplete or duplicated sweep")
    result = []
    for rate in RATES:
        for variant in methods:
            row = {"missing_pct": rate, "variant": variant, "n": len(seeds)}
            for key in FIELDS:
                values = [float(by_key[rate, variant, s][key]) for s in seeds]
                row[key] = mean(values)
                row[key + "_sd"] = stdev(values) if len(values) > 1 else ""
                row[key + "_delta"] = row[key + "_wins"] = ""
                if variant != "full":
                    diffs = [
                        float(by_key[rate, "full", s][key]) - v
                        for s, v in zip(seeds, values)
                    ]
                    row[key + "_delta"] = mean(diffs)
                    row[key + "_wins"] = sum(d > 0 for d in diffs)
            result.append(row)
    return result


def write(path, rows, *, ending="\n"):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator=ending)
        w.writeheader()
        w.writerows(rows)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    cli.add_argument("--out", type=Path)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--joint", action="store_true", help="Run the v5 sweep and scaling controls"
    )
    modes.add_argument(
        "--balanced",
        action="store_true",
        help="Run v6 with both capped and uncapped controls",
    )
    modes.add_argument(
        "--support", action="store_true", help="Run v7 with bias and mapping controls"
    )
    modes.add_argument(
        "--context", action="store_true", help="Cross the v7 and v8 starts and updates"
    )
    modes.add_argument("--evidence", action="store_true", help="Run the v4 sweep")
    args = cli.parse_args()
    flags = (args.joint, args.balanced, args.support, args.context)
    extended = args.evidence or any(flags)
    mode = method_name(*flags)
    if extended and len(set(args.seeds)) != len(args.seeds):
        cli.error("Use distinct seeds for paired comparisons")
    if args.out is None:
        args.out = Path("runs") / mode / "sweep" if extended else Path("runs/sweep")
    args.out.mkdir(parents=True, exist_ok=True)
    data = load("corel5k")
    # Later splits need the same view count but no descriptor copies.
    masks_only = ([x[:, :0] for x in data[0]], data[1])
    trials = []
    for seed in args.seeds:
        results = []
        previous = None
        blocks = None
        for rate in RATES:
            source = data if blocks is None else masks_only
            t = split(source, seed, limit=2000, s=rate / 100)
            if previous is not None and np.any(previous & ~t.hidden):
                raise ValueError("Non-nested label masks")
            previous = t.hidden
            if extended:
                if blocks is None:
                    blocks = prepare_blocks(t.raw, t.ox)
                    ids, ox, train = t.ids, t.ox, t.train
                else:
                    np.testing.assert_array_equal(t.ids, ids)
                    np.testing.assert_array_equal(t.ox, ox)
                    np.testing.assert_array_equal(t.train, train)
                runs = evaluate_evidence(t, seed, blocks, *flags)
            else:
                runs = evaluate(t, seed)
            results.extend(dict(missing_pct=rate, **r) for r in runs)
            print(seed, rate, flush=True)
        write(
            args.out / f"corel5k_{seed:02}.csv",
            results,
            ending="\n" if extended else "\r\n",
        )
        if extended:
            trials.extend(results)
    if extended:
        write(
            args.out / f"{mode}_sweep.csv",
            summarize(trials, args.seeds, *flags),
        )


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
