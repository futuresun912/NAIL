"""Isolate HSIC scaling and score penalties on the new image splits.

The five Gaussian configurations use identical prepared views and weak labels.
Report raw head HSIC and mean centered kernel alignment (CKA) to distinguish
lower dependence estimates from a simple reduction of mapping scale.
"""

import argparse
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from experiments.evidence import write
from experiments.precision_diagnostics import SEEDS
from experiments.recall_diagnostics import decisions
from experiments.transfer import score
from nail import prepare_transfer, transfer_options
from nail.data import load, split
from nail.transfer import _precision_options


def dependence(heads, sigma):
    """Summarize unordered pairs with a common Gaussian bandwidth."""
    k = len(heads[0])
    if k < 2:
        return 0.0, 0.0
    grams = []
    for u in heads:
        g = u @ u.T
        d = g.diagonal()
        kernel = np.exp(-np.maximum(d[:, None] + d - 2 * g, 0) / (2 * sigma**2))
        kernel -= kernel.mean(0)
        kernel -= kernel.mean(1, keepdims=True)
        grams.append(kernel.ravel())
    h = np.stack(grams)
    s = (h @ h.T) / (k - 1) ** 2
    norm = np.sqrt(s.diagonal())
    denom = norm[:, None] * norm
    cka = np.divide(s, denom, out=np.zeros_like(s), where=denom > 1e-15)
    pairs = np.triu_indices(len(heads), 1)
    return float(s[pairs].mean()), float(cka[pairs].mean())


def controls(t, name, seed):
    """Compare each component against a matched baseline using one view cache."""
    weak = t.weak
    cfg = transfer_options(seed=seed, precision=True)
    cache = prepare_transfer(t.raw, t.ox, weak.shape[1], cfg)
    kw = {"nonempty": name == "pascal07"}
    models = cache.fit(weak, compare_precision=True, **kw)
    model = models["precision"]
    k = model.F.shape[1]
    effective = _precision_options(cfg, k).mu
    # Both versions use exactly the same view kernels. Matching the
    # effective weight in v11 isolates v12's post-optimization penalty.
    methods = {
        "scaled_only": replace(cfg, precision=False, ranking=True, mu=effective),
        "no_hsic": replace(cfg, variant="no_hsic"),
        "penalty_only": replace(cfg, mu=cfg.mu * cfg.mu / effective),
    }
    for method, opt in methods.items():
        models[method] = replace(cache, options=opt).fit(weak, **kw)
    for base, adjusted in (("scaled_only", "precision"), ("ranking", "penalty_only")):
        a, b = models[base], models[adjusted]
        np.testing.assert_allclose(a.trace, b.trace, rtol=1e-11, atol=1e-11)
        np.testing.assert_allclose(
            a.scores()[t.oy], b.scores()[t.oy], rtol=1e-11, atol=1e-11
        )
    rows = []
    for method, m in models.items():
        hsic, cka = dependence(m.U, cfg.sigma)
        p = m.scores()
        for task in ("hidden", "holdout"):
            mask = getattr(t, task)
            d = decisions(t.y, p, mask, 0.5)
            rare = {}
            if name == "corel5k":
                rare = decisions(t.y, p, mask & ((weak > 0).sum(0) <= 5), 0.5)
            rows.append(
                dict(
                    dataset=name,
                    seed=seed,
                    method=method,
                    task=task,
                    hsic=hsic,
                    cka=cka,
                    fp=d["fp"],
                    fn=d["fn"],
                    rare_fp=rare.get("fp", ""),
                    rare_fn=rare.get("fn", ""),
                    **score(t, p, mask),
                )
            )
    return rows


def run(root):
    root.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in ("corel5k", "pascal07"):
        data = load(name)
        for seed in SEEDS[10:]:
            t = split(data, seed, limit=2000)
            rows.extend(controls(t, name, seed))
            print(name, seed, flush=True)
            del t
        del data
    write(root / "control_trials.csv", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, default=Path("runs/precision"))
    with threadpool_limits(limits=1):
        run(cli.parse_args().root)
