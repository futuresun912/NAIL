"""Isolate soft propagation, losses, HSIC and weighting at 50% missingness."""

import argparse
import sys
from collections import defaultdict
from dataclasses import replace
from pathlib import Path
from statistics import mean

from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import write
from experiments.transfer import FIELDS, score
from nail import fit_refined, optimize, refined_options, transfer_options
from nail.data import SIZES, load, split
from nail.refine import prepare_blocks
from nail.transfer import transfer_start


def cases(t, seed, name, noisy, evidence=False, joint=False):
    evidence = evidence or joint
    nonempty = name == "pascal07"
    noise = 10000 + seed if noisy else None
    weak = t.weak
    opt = transfer_options(seed=seed, joint=joint)
    if noisy and not evidence:
        yield (
            "v2",
            fit_refined(
                t.raw, weak, t.ox, refined_options(seed=seed), noise=noise
            ).scores(),
        )
    blocks = prepare_blocks(t.raw, t.ox, noise=noise)
    prep, rel = blocks.combine(weak, sharpen=True)
    warm = transfer_start(prep, weak, opt.ridge, nonempty=nonempty, evidence=evidence)

    def fit(o, start=warm):
        return optimize(
            prep, weak, o, start, reliability=rel, residual=1.0, canonical=True
        ).scores()

    if noisy and joint:
        yield "v4", fit(replace(opt, joint=False))
    elif noisy and evidence:
        yield "v3", fit(opt, transfer_start(prep, weak, opt.ridge, nonempty=nonempty))
    for variant in ("full", "squared", "no_hsic", "bce"):
        yield variant, fit(replace(opt, variant=variant))
    yield (
        "no_propagation",
        fit(
            opt,
            transfer_start(
                prep,
                weak,
                opt.ridge,
                nonempty=nonempty,
                propagate=False,
                evidence=evidence,
            ),
        ),
    )
    # Recompute the fused kernel and the warm scores with uniform weights.
    flat, weights = blocks.combine(weak, adaptive=False)
    start = transfer_start(flat, weak, opt.ridge, nonempty=nonempty, evidence=evidence)
    uniform = optimize(
        flat,
        weak,
        replace(opt, variant="uniform"),
        start,
        reliability=weights,
        residual=1.0,
        canonical=True,
    )
    yield "uniform", uniform.scores()


def summary(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["dataset"], r["noise"], r["task"], r["variant"]].append(r)
    result = []
    for (dataset, noise, task, variant), items in sorted(groups.items()):
        if [r["seed"] for r in items] != list(range(1, 11)):
            raise ValueError("Incomplete ablation")
        result.append(
            dict(
                dataset=dataset,
                noise=noise,
                task=task,
                variant=variant,
                n=len(items),
                **{key: mean(r[key] for r in items) for key in FIELDS},
            )
        )
    return result


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", nargs="+", choices=list(SIZES), default=list(SIZES))
    cli.add_argument("--out", type=Path)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--evidence", action="store_true", help="Run v4 ablations")
    modes.add_argument("--joint", action="store_true", help="Run v5 ablations")
    args = cli.parse_args()
    mode = "joint" if args.joint else ("evidence" if args.evidence else "transfer")
    if args.out is None:
        args.out = Path("runs") / mode
    all_rows = []
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.data:
        data = load(name)
        results = []
        for seed in range(1, 11):
            t = split(
                data, seed, limit=2000 if name in ("corel5k", "pascal07") else None
            )
            for noisy in [False, True] if name == "emotions" else [False]:
                for label, p in cases(t, seed, name, noisy, args.evidence, args.joint):
                    for task, mask in [("hidden", t.hidden), ("holdout", t.holdout)]:
                        results.append(
                            dict(
                                dataset=name,
                                seed=seed,
                                noise=int(noisy),
                                task=task,
                                variant=label,
                                **score(t, p, mask),
                            )
                        )
            print(name, seed, flush=True)
        write(args.out / f"ablate_{name}.csv", results)
        all_rows.extend(results)
    if args.evidence or args.joint:
        write(args.out / f"{mode}_ablation.csv", summary(all_rows))


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
