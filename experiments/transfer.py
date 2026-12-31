"""Paired v3 evaluation. Run from the repository root, then use --audit."""

import argparse
import csv
import sys
from pathlib import Path
from statistics import mean, median, stdev
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nail import fit_refined, fit_transfer, refined_options, transfer_options
from nail.data import SIZES, load, split
from nail.metrics import metrics

SEEDS = tuple(range(1, 11)) + tuple(range(301, 311))
FIELDS = ("hs", "ap", "rs", "auc", "f1", "recall")


def score(t, p, mask):
    m = metrics(t.y, p, mask)
    positive = t.y[mask] > 0
    pred = p[mask] > 0.5
    hits = np.count_nonzero(pred & positive)
    m["f1"] = 2 * hits / max(1, positive.sum() + pred.sum())
    m["recall"] = hits / max(1, positive.sum())
    return m


def write(path, rows):
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def trial(name, seed, t, root, reference=None):
    prefix = root / f"{name}_{seed:03}"
    rows = []
    weak = t.weak
    nonempty = name == "pascal07"
    archive = {"ids": t.ids, "ox": t.ox, "oy": t.oy, "train": t.train}

    def record(label, p, model=None, cpu="", wall=""):
        if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
            raise ValueError("Invalid probability matrix")
        if model is not None and (
            not np.isfinite(model.trace).all()
            or (model.trace[:, 1] > model.trace[:, 0] + 1.0e-10).any()
        ):
            raise ArithmeticError("Line search failed")
        for task, mask in [("hidden", t.hidden), ("holdout", t.holdout)]:
            rows.append(
                dict(
                    dataset=name,
                    seed=seed,
                    model=label,
                    task=task,
                    cpu=cpu,
                    wall=wall,
                    steps=len(model.trace) if model is not None else 0,
                    **score(t, p, mask),
                )
            )

    configs = [
        ("v2", fit_refined, refined_options(seed=seed), {}),
        ("v2_short", fit_refined, refined_options(seed=seed, iterations=2), {}),
        ("v3", fit_transfer, transfer_options(seed=seed), {"nonempty": nonempty}),
    ]
    if seed % 2:
        configs.reverse()
    i = seed % 3
    for label, fn, cfg, kw in configs[i:] + configs[:i]:
        start = perf_counter()
        tic = process_time()
        m = fn(t.raw, weak, t.ox, cfg, **kw)
        p = m.scores()
        cpu = process_time() - tic
        wall = perf_counter() - start
        archive[label] = p
        record(label, p, m, cpu, wall)
        if label == "v3":
            record("start", m.initial)
            archive.update(
                alpha=m.alpha, beta=m.beta, trace=m.trace, reliability=m.reliability
            )
        if reference and seed <= 10 and label == "v2":
            with np.load(reference / f"{name}_{seed:02}.npz") as old:
                for k in ("ids", "ox", "oy", "train"):
                    np.testing.assert_array_equal(archive[k], old[k])
                np.testing.assert_allclose(p, old["v2"], rtol=1e-7, atol=1e-8)
        del m, p
    if seed <= 10:
        m = fit_transfer(
            t.raw,
            weak,
            t.ox,
            transfer_options(seed=seed, kernel="linear"),
            nonempty=nonempty,
        )
        archive["linear"] = m.scores()
        record("linear", archive["linear"], m)
    if nonempty:
        m = fit_transfer(t.raw, weak, t.ox, transfer_options(seed=seed))
        archive["unrestricted"] = m.scores()
        record("unrestricted", archive["unrestricted"], m)
    np.savez_compressed(prefix.with_suffix(".npz"), **archive)
    write(prefix.with_suffix(".csv"), rows)
    print(name, seed, flush=True)


def verify_one(root, name, seed, t, replay):
    path = root / f"{name}_{seed:03}"
    with path.with_suffix(".csv").open() as fp:
        rows = list(csv.DictReader(fp))
    methods = {"v2", "v2_short", "v3", "start"}
    if seed <= 10:
        methods.add("linear")
    if name == "pascal07":
        methods.add("unrestricted")
    index = {(r["model"], r["task"]): r for r in rows}
    if (
        len(index) != len(rows)
        or set(index) != {(m, task) for m in methods for task in ("hidden", "holdout")}
        or any(r["dataset"] != name or int(r["seed"]) != seed for r in rows)
    ):
        raise ValueError(f"Incomplete or duplicated records in {path}")
    with np.load(path.with_suffix(".npz")) as z:
        for k in ("ids", "ox", "oy", "train"):
            np.testing.assert_array_equal(z[k], getattr(t, k))
        if t.oy[~t.train].any() or not t.ox.any(1).all():
            raise ValueError("Invalid masks")
        for label in [0, 1]:
            pool = (t.y == label) & t.train[:, None]
            np.testing.assert_array_equal((pool & t.hidden).sum(0), pool.sum(0) // 2)
        for k in ("alpha", "reliability"):
            np.testing.assert_allclose(z[k].sum(), 1.0)
            if np.any(z[k] < 0):
                raise ValueError("Negative weight")
        np.testing.assert_allclose(np.linalg.norm(z["beta"], axis=1), 1.0)
        trace = z["trace"]
        if (
            len(trace) != int(index["v3", "hidden"]["steps"])
            or not np.isfinite(trace).all()
            or (trace[:, 1] > trace[:, 0] + 1.0e-10).any()
        ):
            raise ArithmeticError("Bad trace")
        for model in sorted(methods - {"start"}):
            p = z[model]
            if not np.isfinite(p).all() or (p < 0).any() or (p > 1).any():
                raise ValueError("Bad scores")
            for task, mask in [("hidden", t.hidden), ("holdout", t.holdout)]:
                for k, v in score(t, p, mask).items():
                    np.testing.assert_allclose(
                        float(index[model, task][k]), v, rtol=0, atol=1.0e-12
                    )
        if replay:
            fitted = fit_transfer(
                t.raw,
                t.weak,
                t.ox,
                transfer_options(seed=seed),
                nonempty=name == "pascal07",
            )
            np.testing.assert_allclose(fitted.scores(), z["v3"], rtol=1e-7, atol=1e-8)
            for task, mask in [("hidden", t.hidden), ("holdout", t.holdout)]:
                for k, v in score(t, fitted.initial, mask).items():
                    np.testing.assert_allclose(
                        float(index["start", task][k]), v, atol=1.0e-8
                    )
    return rows


def summarize(rows):
    from collections import defaultdict

    groups = defaultdict(list)
    for r in rows:
        suite = "main" if int(r["seed"]) <= 10 else "confirm"
        groups[suite, r["dataset"], r["task"], r["model"]].append(r)
    summary = []
    for (suite, name, task, model), group in sorted(groups.items()):
        row = {
            "suite": suite,
            "dataset": name,
            "task": task,
            "model": model,
            "n": len(group),
        }
        for key in FIELDS:
            x = [float(r[key]) for r in group]
            row[key] = mean(x)
            row[key + "_sd"] = stdev(x)
            if model == "v3":
                b = groups[suite, name, task, "v2"]
                np.testing.assert_array_equal(
                    [r["seed"] for r in group], [r["seed"] for r in b]
                )
                delta = [v - float(base[key]) for v, base in zip(x, b)]
                row[key + "_delta"] = mean(delta)
                row[key + "_wins"] = sum(d > 0 for d in delta)
            else:
                row[key + "_delta"] = row[key + "_wins"] = ""
        for key in ["cpu", "wall"]:
            row[key + "_median"] = (
                median(float(r[key]) for r in group) if group[0][key] else ""
            )
            for method in ["v2", "v2_short"]:
                b = groups[suite, name, task, method]
                row[key + "_vs_" + method] = (
                    median(float(q[key]) / float(r[key]) for q, r in zip(b, group))
                    if model == "v3"
                    else ""
                )
        summary.append(row)
    return summary


def audit(root, replay):
    trials = []
    for name in SIZES:
        xs, y = load(name)
        # Only replay needs the feature columns. Preserve view count and rows.
        dummy = [x[:, :1] for x in xs]
        for seed in SEEDS:
            rerun = replay and seed in (1, 301)
            t = split(
                (xs if rerun else dummy, y),
                seed,
                limit=2000 if name in ("corel5k", "pascal07") else None,
            )
            trials.extend(verify_one(root, name, seed, t, rerun))
        print(name, "checked", len(SEEDS), "pairs", flush=True)
    write(root / "trials.csv", trials)
    write(root / "transfer_summary.csv", summarize(trials))


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--data", choices=list(SIZES), nargs="+", default=list(SIZES))
    cli.add_argument("--seeds", type=int, nargs="+", default=list(SEEDS))
    cli.add_argument("--out", type=Path, default=Path("runs/transfer"))
    cli.add_argument(
        "--reference", type=Path, help="Optional v2 archive at runs/v2/main"
    )
    cli.add_argument("--audit", action="store_true")
    cli.add_argument("--replay", action="store_true")
    a = cli.parse_args()
    if a.audit or a.replay:
        audit(a.out, a.replay)
        return
    a.out.mkdir(parents=True, exist_ok=True)
    for name in a.data:
        data = load(name)
        for seed in a.seeds:
            t = split(
                data, seed, limit=2000 if name in ("corel5k", "pascal07") else None
            )
            trial(name, seed, t, a.out, a.reference)


if __name__ == "__main__":
    with threadpool_limits(limits=1):
        main()
