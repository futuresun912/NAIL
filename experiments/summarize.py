"""Summarize the matching Corel5k sweep, runtime trials and Table 1 comparisons."""

import argparse
import csv
from pathlib import Path
from statistics import mean, median, stdev

# HS and AP from https://arxiv.org/pdf/2201.01079, Table 1.
# Each row gives NAIL (Gaussian) followed by NAIL-L (linear).
TARGETS = {
    "emotions": ((0.7135, 0.7017), (0.6920, 0.6923)),
    "yeast": ((0.7462, 0.7235), (0.7522, 0.7267)),
    "corel5k": ((0.9800, 0.3436), (0.9792, 0.3594)),
    "pascal07": ((0.9480, 0.4828), (0.9450, 0.4892)),
}


def read(path):
    with path.open() as fp:
        return list(csv.DictReader(fp))


def save(path, rows):
    with path.open("w", newline="") as fp:
        w = csv.DictWriter(fp, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def summarize(root):
    main = {
        (r["dataset"], r["method"]): r
        for r in read(root / "summary.csv")
        if r["suite"] == "v2" and r["task"] == "hidden"
    }
    table = []
    for name, pair in TARGETS.items():
        for model, targets in zip(("v2", "linear"), pair):
            row = main[name, model]
            for field, target in zip(("hs", "ap"), targets):
                value = float(row[field])
                table.append(
                    {
                        "dataset": name,
                        "method": model,
                        "metric": field,
                        "reference": target,
                        "mean": value,
                        "sample_sd": row[field + "_sd"],
                        "gap": value - target,
                    }
                )
    save(root / "comparison.csv", table)
    variants = ("full", "squared", "no_hsic", "uniform")
    rates = (10, 20, 30, 40, 50)
    sweep = []
    for seed in range(1, 11):
        data = read(root / "sweep" / f"corel5k_{seed:02}.csv")
        if len(data) != 20 or {
            (int(r["seed"]), int(r["missing_pct"]), r["variant"]) for r in data
        } != {(seed, s, v) for s in rates for v in variants}:
            raise ValueError("Incomplete sweep")
        sweep.extend(data)
    results = []
    for rate in rates:
        for variant in variants:
            group = [
                r
                for r in sweep
                if int(r["missing_pct"]) == rate and r["variant"] == variant
            ]
            row = {"missing_pct": rate, "variant": variant, "n": len(group)}
            for k in ("rs", "auc", "ap", "hs"):
                a = [float(r[k]) for r in group]
                row[k] = mean(a)
                row[k + "_sd"] = stdev(a)
                if (
                    rate == 50
                    and variant == "full"
                    and abs(mean(a) - float(main["corel5k", "linear"][k])) > 1e-10
                ):
                    raise ValueError(
                        "The 50% endpoint fails to reproduce the linear trial"
                    )
            results.append(row)
    save(root / "sweep_summary.csv", results)

    speeds = []
    for name in TARGETS:
        rows = read(root / "benchmark" / f"{name}.csv")
        triplets = {(int(r["seed"]), r["method"]): r for r in rows}
        seeds = range(101, 111)
        if (
            len(rows) != 30
            or set(triplets) != {(i, m) for i in seeds for m in ("v1", "v1_6", "v2")}
            or any(r["dataset"] != name for r in rows)
        ):
            raise ValueError("Expected one complete timing triplet for each seed")
        for baseline in ("v1", "v1_6"):
            row = {"dataset": name, "baseline": baseline, "n": len(seeds)}
            for key in ("cpu", "wall"):
                pairs = [
                    (float(triplets[i, baseline][key]), float(triplets[i, "v2"][key]))
                    for i in seeds
                ]
                row[key + "_baseline_s"] = median(x for x, y in pairs)
                row[key + "_v2_s"] = median(y for x, y in pairs)
                row[key + "_speedup"] = median(x / y for x, y in pairs)
                row[key + "_wins"] = sum(x > y for x, y in pairs)
            for key in ("hs", "ap"):
                row[key + "_baseline"] = mean(
                    float(triplets[i, baseline][key]) for i in seeds
                )
                row[key + "_v2"] = mean(float(triplets[i, "v2"][key]) for i in seeds)
            speeds.append(row)
    save(root / "speed.csv", speeds)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--base", type=Path, default=Path("runs"))
    summarize(cli.parse_args().base)
