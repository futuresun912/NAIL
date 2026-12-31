"""Compare the fixed v1 and v2 recipes on matched masks. Run from project root."""

import argparse
import csv
import sys
from dataclasses import replace
from pathlib import Path
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nail.data import SIZES, load, split
from nail.decision import observed_density_cutoff
from nail.metrics import metrics
from nail.model import Options, fit, optimize
from nail.refine import fit_refined, prepare_views, refined_start


def run_one(name, t, seed, out, ablate=True, noise=False, check_v1=None):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    weak = t.weak
    options = Options(mu=100.0, iterations=6, ridge=8.0, seed=seed)
    noise_seed = 10000 + seed if noise else None
    archive = {"ids": t.ids, "ox": t.ox, "oy": t.oy, "train": t.train}

    def record(method, p, model=None, cpu=0.0, wall=0.0):
        if not np.isfinite(p).all():
            raise ValueError("Nonfinite prediction")
        for task, mask in [("hidden", t.hidden), ("holdout", t.holdout)]:
            scores = metrics(t.y, p, mask)
            info = {}
            for rule, cut in [
                ("fixed", 0.5),
                ("density", observed_density_cutoff(p, weak, mask)),
            ]:
                gt = t.y[mask] > 0
                pred = p[mask] > cut
                tp = (pred & gt).sum()
                info.update(
                    {
                        rule + "_hs": np.mean(gt == pred),
                        rule + "_recall": tp / max(1, gt.sum()),
                        rule + "_precision": tp / max(1, pred.sum()),
                        rule + "_f1": 2 * tp / max(1, gt.sum() + pred.sum()),
                    }
                )
            rows.append(
                dict(
                    dataset=name,
                    seed=seed,
                    method=method,
                    task=task,
                    cpu=cpu,
                    wall=wall,
                    steps=0 if model is None else len(model.trace),
                    alpha1="" if model is None else model.alpha[0],
                    rel1=""
                    if model is None or model.reliability is None
                    else model.reliability[0],
                    **scores,
                    **info,
                )
            )

    def first():
        cpu = process_time()
        wall = perf_counter()
        if noise:
            from nail.start import prepare

            v1 = optimize(
                prepare(t.raw, t.ox, noise=noise_seed), weak, Options(seed=seed)
            )
        else:
            v1 = fit(t.raw, weak, t.ox, Options(seed=seed))
        p = v1.scores()
        dt = process_time() - cpu
        elapsed = perf_counter() - wall
        if check_v1 is not None and not noise:
            old = Path(check_v1) / f"{name}_{seed:02}_s50.npz"
            with np.load(old) as prev:
                for key in ("ids", "ox", "oy", "train"):
                    np.testing.assert_array_equal(prev[key], archive[key])
                np.testing.assert_allclose(prev["gaussian"], p, atol=1e-9, rtol=1e-8)
        archive["v1"] = p
        record("v1", p, v1, dt, elapsed)

    def second():
        cpu = process_time()
        wall = perf_counter()
        prep, rel = prepare_views(t.raw, t.ox, weak, noise=noise_seed)
        warm = refined_start(prep, weak, options.ridge)
        model = optimize(
            prep, weak, options, warm, reliability=rel, residual=1.0, canonical=True
        )
        p = model.scores()
        dt = process_time() - cpu
        elapsed = perf_counter() - wall
        archive["v2"] = p
        archive["trace"] = model.trace
        archive["alpha"] = model.alpha
        archive["beta"] = model.beta
        archive["reliability"] = rel
        record("v2", p, model, dt, elapsed)
        record("warm", warm)
        record("initial", model.initial)
        return prep, rel, warm

    if seed % 2 == 0:
        first()
    prep, rel, warm = second()
    if seed % 2:
        first()
    if ablate:
        for method, params, residual in [
            ("linear", replace(options, kernel="linear"), 1.0),
            ("no_hsic", replace(options, variant="no_hsic"), 1.0),
            ("squared", replace(options, variant="squared"), 1.0),
            ("bce", replace(options, variant="bce"), 1.0),
            ("no_offset", options, 0.0),
        ]:
            model = optimize(
                prep,
                weak,
                params,
                warm,
                reliability=rel,
                residual=residual,
                canonical=True,
            )
            record(method, model.scores(), model)
            if method == "linear":
                archive["linear"] = model.scores()
        uniform = fit_refined(
            t.raw, weak, t.ox, replace(options, variant="uniform"), noise=noise_seed
        )
        record("uniform", uniform.scores(), uniform)
    stub = out / f"{name}_{seed:02}"
    np.savez_compressed(stub.with_suffix(".npz"), **archive)
    with stub.with_suffix(".csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(name, seed, flush=True)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", nargs="+", choices=list(SIZES), default=list(SIZES))
    cli.add_argument("--seeds", type=int, nargs="+", default=list(range(1, 11)))
    cli.add_argument("--out", default="runs/v2")
    cli.add_argument("--no-ablation", action="store_true")
    cli.add_argument("--noise", action="store_true")
    cli.add_argument("--check-v1", type=Path)
    a = cli.parse_args()
    if a.noise and a.data != ["emotions"]:
        cli.error("Use --noise with --data emotions")
    with threadpool_limits(limits=1):
        for name in a.data:
            data = load(name)
            for seed in a.seeds:
                t = split(
                    data, seed, limit=2000 if name in ("corel5k", "pascal07") else None
                )
                run_one(
                    name,
                    t,
                    seed,
                    Path(a.out) / ("noise" if a.noise else "main"),
                    not a.no_ablation,
                    a.noise,
                    a.check_v1,
                )


if __name__ == "__main__":
    main()
