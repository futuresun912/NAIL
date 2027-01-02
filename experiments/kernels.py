"""Time independent and shared v5 through v9 fits for both HSIC kernels."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import method_name, write
from nail import fit_transfer, transfer_options
from nail.data import SIZES, load, split


def compare(
    t, name, seed, balanced=False, support=False, context=False, calibrated=False
):
    options = transfer_options(
        seed=seed,
        joint=True,
        balanced=balanced or support or context,
        support=support or context,
        context=context,
        calibrated=calibrated,
    )
    inputs = t.raw, t.weak, t.ox
    kw = {"nonempty": name == "pascal07"}
    row = {"dataset": name, "seed": seed}
    predictions = {}
    for mode in ("separate", "shared") if seed % 2 else ("shared", "separate"):
        wall = perf_counter()
        cpu = process_time()
        if mode == "shared":
            models = fit_transfer(*inputs, options, both_kernels=True, **kw)
            predictions[mode] = {k: m.scores() for k, m in models.items()}
            del models
        else:
            predictions[mode] = {
                k: fit_transfer(*inputs, replace(options, kernel=k), **kw).scores()
                for k in ("gaussian", "linear")
            }
        row[mode + "_cpu"] = process_time() - cpu
        row[mode + "_wall"] = perf_counter() - wall
    for clock in ("cpu", "wall"):
        row[clock + "_speedup"] = row["separate_" + clock] / row["shared_" + clock]
    for k in ("gaussian", "linear"):
        a, b = (predictions[m][k] for m in ("separate", "shared"))
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=1e-12)
        row[k + "_max_abs"] = float(abs(a - b).max())
    return row


def run(root, balanced=False, support=False, context=False, calibrated=False):
    root.mkdir(parents=True, exist_ok=True)
    trials = []
    summary = []
    for name in SIZES:
        data = load(name)
        rows = []
        for seed in range(1, 11):
            t = split(
                data, seed, limit=2000 if name in ("corel5k", "pascal07") else None
            )
            rows.append(compare(t, name, seed, balanced, support, context, calibrated))
            print(name, seed, flush=True)
        trials.extend(rows)
        result = {"dataset": name, "n": len(rows)}
        for key in rows[0]:
            if key not in ("dataset", "seed"):
                reduce_values = max if key.endswith("_max_abs") else median
                result[key] = reduce_values(r[key] for r in rows)
        summary.append(result)
    write(root / "kernel_trials.csv", trials)
    mode = method_name(True, balanced, support, context, calibrated)
    write(root / f"{mode}_kernels.csv", summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument(
        "--calibrated", action="store_true", help="Time v9 instead of v5"
    )
    modes.add_argument("--context", action="store_true", help="Time v8 instead of v5")
    modes.add_argument("--support", action="store_true", help="Time v7 instead of v5")
    modes.add_argument("--balanced", action="store_true", help="Time v6 instead of v5")
    args = cli.parse_args()
    mode = method_name(True, args.balanced, args.support, args.context, args.calibrated)
    with threadpool_limits(limits=1):
        run(
            args.out or Path("runs") / mode,
            args.balanced,
            args.support,
            args.context,
            args.calibrated,
        )
