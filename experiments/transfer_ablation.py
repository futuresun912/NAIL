"""Isolate soft propagation, losses, HSIC and weighting at 50% missingness."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transfer import score, write

from nail import fit_refined, fit_transfer, optimize, refined_options, transfer_options
from nail.data import SIZES, load, split
from nail.refine import prepare_views
from nail.transfer import transfer_start


def cases(t, seed, name, noisy):
    nonempty = name == "pascal07"
    noise = 10000 + seed if noisy else None
    weak = t.weak
    opt = transfer_options(seed=seed)
    if noisy:
        yield (
            "v2",
            fit_refined(
                t.raw, weak, t.ox, refined_options(seed=seed), noise=noise
            ).scores(),
        )
    prep, rel = prepare_views(t.raw, t.ox, weak, sharpen=True, noise=noise)
    warm = transfer_start(prep, weak, opt.ridge, nonempty=nonempty)

    def fit(o, start=warm):
        return optimize(
            prep, weak, o, start, reliability=rel, residual=1.0, canonical=True
        ).scores()

    for variant in ("full", "squared", "no_hsic", "bce"):
        yield variant, fit(replace(opt, variant=variant))
    yield (
        "no_propagation",
        fit(
            opt,
            transfer_start(prep, weak, opt.ridge, nonempty=nonempty, propagate=False),
        ),
    )
    yield (
        "uniform",
        fit_transfer(
            t.raw,
            weak,
            t.ox,
            replace(opt, variant="uniform"),
            nonempty=nonempty,
            noise=noise,
        ).scores(),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", nargs="+", choices=list(SIZES), default=list(SIZES))
    cli.add_argument("--out", type=Path, default=Path("runs/transfer"))
    args = cli.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for name in args.data:
        data = load(name)
        results = []
        for seed in range(1, 11):
            t = split(
                data, seed, limit=2000 if name in ("corel5k", "pascal07") else None
            )
            for noisy in [False, True] if name == "emotions" else [False]:
                for label, p in cases(t, seed, name, noisy):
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


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
