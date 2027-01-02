"""Measure post-fit HSIC under both treatments using the same diagnostic."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import method_name, write
from experiments.transfer import score
from nail import optimize, transfer_options
from nail.data import SIZES, load, split
from nail.model import hsic
from nail.refine import prepare_views
from nail.transfer import histogram_options, transfer_start


def compare(t, seed, name, joint=False, balanced=False, support=False, context=False):
    support = support or context
    balanced = balanced or support
    weak = t.weak
    prep, rel = prepare_views(
        t.raw, t.ox, weak, sharpen=True, **histogram_options(weak, context)
    )
    warm = transfer_start(
        prep,
        weak,
        nonempty=name == "pascal07",
        evidence=True,
        balanced=balanced,
        support=support,
        context=context,
    )
    for kernel in ("gaussian", "linear"):
        cfg = transfer_options(
            kernel=kernel,
            seed=seed,
            joint=joint or balanced,
            balanced=balanced,
            support=support,
            context=context,
        )
        row = {"dataset": name, "seed": seed, "kernel": kernel}
        scores = {}
        for variant in ("full", "no_hsic"):
            model = optimize(
                prep,
                weak,
                replace(cfg, variant=variant),
                warm,
                reliability=rel,
                residual=1.0,
                canonical=True,
            )
            # Always re-enable the diagnostic and recompute from final maps.
            # Disabled training otherwise reports a zero matrix by definition.
            _, s, _ = hsic(model.U, model.beta, cfg, grad=False)
            row[variant + "_pair_mean"] = s.sum() / (len(s) * (len(s) - 1))
            row[variant + "_row_norm"] = np.linalg.norm(s, axis=1).sum()
            scores[variant] = model.scores()
            m = score(t, scores[variant], t.hidden)
            for field in ("hs", "ap", "rs"):
                row[variant + "_" + field] = m[field]
        a, b = scores["full"][t.hidden], scores["no_hsic"][t.hidden]
        row["mean_score_change"] = np.mean(np.abs(a - b))
        row["decision_changes"] = int(np.count_nonzero((a > 0.5) != (b > 0.5)))
        yield row


def summarize(rows):
    for name, kernel in sorted({(r["dataset"], r["kernel"]) for r in rows}):
        group = [r for r in rows if (r["dataset"], r["kernel"]) == (name, kernel)]
        result = {"dataset": name, "kernel": kernel, "n": len(group)}
        for k in group[0]:
            if k not in ("dataset", "kernel", "seed", "decision_changes"):
                result[k] = mean(r[k] for r in group)
        result["lower_row_norm"] = sum(
            r["full_row_norm"] < r["no_hsic_row_norm"] for r in group
        )
        result["total_decision_changes"] = sum(r["decision_changes"] for r in group)
        yield result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--joint", action="store_true", help="Run v5 instead of v4")
    modes.add_argument("--balanced", action="store_true", help="Run v6 instead of v4")
    modes.add_argument("--context", action="store_true", help="Run v8")
    modes.add_argument("--support", action="store_true", help="Run v7 instead of v4")
    args = cli.parse_args()
    mode = method_name(args.joint, args.balanced, args.support, args.context)
    if args.out is None:
        args.out = Path("runs") / mode
    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in SIZES:
        data = load(name)
        for seed in range(1, 11):
            t = split(
                data, seed, limit=2000 if name in ("corel5k", "pascal07") else None
            )
            rows.extend(
                compare(
                    t, seed, name, args.joint, args.balanced, args.support, args.context
                )
            )
            print(name, seed, flush=True)
    write(args.out / "dependence_trials.csv", rows)
    write(args.out / f"{mode}_dependence.csv", list(summarize(rows)))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
