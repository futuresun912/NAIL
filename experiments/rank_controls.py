"""Matched v11 ablations and a misaligned view on the ten new image splits."""

import argparse
import sys
from dataclasses import replace
from pathlib import Path
from statistics import mean

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import write
from experiments.frequency import by_support
from experiments.rank_diagnostics import SEEDS, ranking
from experiments.transfer import score
from experiments.view_noise import permute_observed
from nail import prepare_transfer, transfer_options
from nail.data import load, split
from nail.model import hsic
from nail.transfer import TransferViews


def controls(t, name, seed):
    """Use the same label mask, feature rows and optimizer for every variant."""
    (v,) = [i for i, x in enumerate(t.raw) if x.shape[1] == 1000]
    weak = t.weak
    opt = transfer_options(seed=seed, ranking=True)
    medium = name == "pascal07"
    for condition in ("clean", "shuffled"):
        xs = t.raw if condition == "clean" else permute_observed(t.raw, t.ox, v, seed)
        cache = prepare_transfer(xs, t.ox, weak.shape[1], opt)
        variants = ["full", "uniform"]
        if condition == "clean":
            variants.extend(["no_hsic", "squared", "bce"])
            if cache.composed is not None:
                variants.append("kernel_only")
        for variant in variants:
            if variant == "kernel_only":
                # Keep the composed kernel but turn off the posterior shift.
                cfg = replace(opt, ranking=False, recall=True)
                trial = TransferViews(cache.composed, cache.labels, cfg)
            else:
                trial = replace(cache, options=replace(opt, variant=variant))
            model = trial.fit(weak, nonempty=medium)
            p = model.scores()
            trace = model.trace
            if not np.isfinite(trace).all() or np.any(
                trace[:, 1] > trace[:, 0] + 1e-10
            ):
                raise ValueError("Invalid descent trace")
            # Keep the diagnostic enabled even for the no-HSIC fit.
            _, S, _ = hsic(model.U, model.beta, opt, grad=False)
            dependence = float(np.linalg.norm(S, axis=1).sum())
            for task, mask in [("hidden", t.hidden), ("holdout", t.holdout)]:
                rare = {}
                if not medium:
                    rare = next(
                        (
                            r
                            for r in by_support(weak, t.y, p, mask)
                            if r["support"] == "0-5"
                        ),
                        {},
                    )
                    subset = mask & ((weak > 0).sum(0) <= 5)
                    rare.update(ranking(t.y, p, subset))
                metrics = score(t, p, mask)
                yield {
                    "dataset": name,
                    "seed": seed,
                    "condition": condition,
                    "variant": variant,
                    "task": task,
                    "alpha": model.alpha[v],
                    "dependence": dependence,
                    "hs": metrics["hs"],
                    "ap": metrics["ap"],
                    "rs": metrics["rs"],
                    "f1": metrics["f1"],
                    "auc": metrics["auc"],
                    "rare_within_rank": rare.get("win_fraction", ""),
                    "rare_pooled_ap": rare.get("pooled_ap", ""),
                    "rare_recall": rare.get("recall", ""),
                }
        del cache, trial, model


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    trials = []
    for name in ("corel5k", "pascal07"):
        data = load(name)
        for seed in SEEDS:
            if seed <= 10:
                continue
            t = split(data, seed, limit=2000)
            trials.extend(controls(t, name, seed))
            print(name, seed, flush=True)
        del data
    keys = ("dataset", "condition", "variant", "task")
    groups = {}
    for trial in trials:
        key = tuple(trial[k] for k in keys)
        groups.setdefault(key, []).append(trial)
    rows = []
    for key, group in groups.items():
        row = {**dict(zip(keys, key)), "n": len(group)}
        for metric in group[0]:
            if metric not in keys and metric != "seed":
                row[metric] = (
                    mean(r[metric] for r in group)
                    if all(r[metric] != "" for r in group)
                    else ""
                )
        rows.append(row)
    write(root / "control_trials.csv", trials)
    write(root / "rank_controls.csv", rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/ranking"))
    with threadpool_limits(limits=1):
        run(parser.parse_args().out)
