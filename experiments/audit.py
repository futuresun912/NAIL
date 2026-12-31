"""Recompute metrics for v1 and v2 and create compact paired summaries."""

import argparse
import csv
import sys
from collections import defaultdict
from pathlib import Path
from statistics import mean, median, stdev

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nail.data import SIZES, load, split
from nail.decision import observed_density_cutoff
from nail.metrics import metrics
from nail.model import Options
from nail.refine import fit_refined


def check(t, archive, table, replay=False, noise=None):
    with np.load(archive) as z:
        for key in ("ids", "ox", "oy", "train"):
            np.testing.assert_array_equal(z[key], getattr(t, key))
        assert np.all(t.ox.any(1)) and not np.any(t.oy[~t.train])
        for label in (0, 1):
            pool = (t.y == label) & t.train[:, None]
            np.testing.assert_array_equal((pool & t.hidden).sum(0), pool.sum(0) // 2)
        trace = z["trace"]
        if not np.isfinite(trace).all() or (trace[:, 1] > trace[:, 0] + 1e-10).any():
            raise ValueError(f"Failed descent check in {archive}")
        np.testing.assert_allclose(z["alpha"].sum(), 1.0)
        np.testing.assert_allclose(z["reliability"].sum(), 1.0)
        np.testing.assert_allclose(np.linalg.norm(z["beta"], axis=1), 1.0)
        for method in ("v1", "v2", "linear"):
            if method == "linear" and (method, "hidden") not in table:
                continue
            p = z[method]
            if not np.isfinite(p).all() or not ((0 <= p) & (p <= 1)).all():
                raise ValueError("Invalid scores")
            for task, mask in [("hidden", t.hidden), ("holdout", t.holdout)]:
                row = table[method, task]
                scores = metrics(t.y, p, mask)
                for rule, cut in [
                    ("fixed", 0.5),
                    ("density", observed_density_cutoff(p, t.weak, mask)),
                ]:
                    y = t.y[mask] > 0
                    pred = p[mask] > cut
                    tp = (y & pred).sum()
                    scores[rule + "_hs"] = np.mean(y == pred)
                    scores[rule + "_recall"] = tp / max(1, y.sum())
                    scores[rule + "_precision"] = tp / max(1, pred.sum())
                    scores[rule + "_f1"] = 2 * tp / max(1, pred.sum() + y.sum())
                for field, value in scores.items():
                    np.testing.assert_allclose(
                        value, float(row[field]), rtol=0, atol=1e-12
                    )
            if replay and method == "v2":
                o = Options(
                    mu=100,
                    ridge=8.0,
                    iterations=6,
                    seed=int(table["v2", "hidden"]["seed"]),
                )
                m = fit_refined(t.raw, t.weak, t.ox, o, noise=noise)
                np.testing.assert_allclose(p, m.scores(), atol=1e-8, rtol=1e-7)


def write(path, rows):
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def audit(base, checks, replay):
    full = []
    summary = []
    pairs = []
    for path in [
        base / "v2" / "main",
        base / "confirm" / "main",
        base / "v2" / "noise",
    ]:
        suite = path.parent.name if path.name == "main" else "noise"
        seeds = range(101, 111) if suite == "confirm" else range(1, 11)
        for name in ["emotions"] if suite == "noise" else list(SIZES):
            data = load(name) if checks else None
            groups = defaultdict(list)
            for seed in seeds:
                f = path / f"{name}_{seed:02}.csv"
                with f.open() as fp:
                    rows = list(csv.DictReader(fp))
                table = {}
                for r in rows:
                    assert int(r["seed"]) == seed and r["dataset"] == name
                    entry = (r["method"], r["task"])
                    if entry in table:
                        raise ValueError("Duplicate row")
                    table[entry] = r
                    groups[entry].append(r)
                    full.append(dict(suite=suite, **r))
                expected = {"v1", "v2", "initial", "warm"}
                if suite != "confirm":
                    expected.update(
                        {"bce", "uniform", "no_offset", "squared", "no_hsic", "linear"}
                    )
                if set(table) != {
                    (method, task)
                    for method in expected
                    for task in ("hidden", "holdout")
                }:
                    raise ValueError(f"Incomplete run in {f}")
                if checks:
                    t = split(
                        data,
                        seed,
                        limit=2000 if name in ("corel5k", "pascal07") else None,
                    )
                    check(
                        t,
                        f.with_suffix(".npz"),
                        table,
                        replay and seed == seeds.start,
                        seed + 10000 if suite == "noise" else None,
                    )
            for (method, task), g in sorted(groups.items()):
                row = {
                    "suite": suite,
                    "dataset": name,
                    "method": method,
                    "task": task,
                    "n": len(g),
                }
                for key in [
                    "hs",
                    "ap",
                    "rs",
                    "auc",
                    "fixed_recall",
                    "fixed_f1",
                    "density_hs",
                    "density_recall",
                    "density_f1",
                ]:
                    vals = [float(r[key]) for r in g]
                    if not np.isfinite(vals).all():
                        raise ValueError(f"Missing metric {key}")
                    row[key] = mean(vals)
                    row[key + "_sd"] = stdev(vals)
                for key in ["cpu", "wall", "steps", "alpha1", "rel1"]:
                    row[key] = (
                        median(float(r[key]) for r in g)
                        if g[0][key]
                        and (key not in ["cpu", "wall"] or method in ["v1", "v2"])
                        else ""
                    )
                summary.append(row)
            for task in ["hidden", "holdout"]:
                for key in [
                    "hs",
                    "ap",
                    "rs",
                    "auc",
                    "fixed_f1",
                    "density_f1",
                    "cpu",
                    "wall",
                ]:
                    x = [float(r[key]) for r in groups["v1", task]]
                    y = [float(r[key]) for r in groups["v2", task]]
                    gap = np.subtract(y, x)
                    pairs.append(
                        {
                            "suite": suite,
                            "dataset": name,
                            "task": task,
                            "metric": key,
                            "mean_v1": mean(x),
                            "mean_v2": mean(y),
                            "delta_mean": mean(gap),
                            "sd_delta": stdev(gap),
                            "wins": int(
                                np.sum(gap < 0 if key in ("cpu", "wall") else gap > 0)
                            ),
                            "ties": int(np.sum(gap == 0)),
                            "median_speedup": median(np.divide(x, y))
                            if key in ("cpu", "wall")
                            else "",
                        }
                    )
            print(f"{suite} {name}: checked {len(seeds)} seeds", flush=True)
    base.mkdir(parents=True, exist_ok=True)
    write(base / "summary.csv", summary)
    write(base / "paired.csv", pairs)
    write(base / "trials.csv", full)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=Path("runs"))
    cli.add_argument("--rescore", action="store_true")
    cli.add_argument("--replay", action="store_true")
    args = cli.parse_args()
    with threadpool_limits(limits=1):
        audit(args.base, args.rescore or args.replay, args.replay)
