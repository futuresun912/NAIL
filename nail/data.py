"""Data loading and repeatable transductive splits. No unobserved value enters fit."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import loadmat

DATA = Path(__file__).resolve().parents[1] / "datasets"
SIZES = {
    "emotions": (593, 6),
    "yeast": (2417, 14),
    "corel5k": (4999, 260),
    "pascal07": (9963, 20),
}


def load(name, root=DATA):
    folder = Path(root) / name
    if name in ("corel5k", "pascal07"):
        m = loadmat(folder / (name + "_six_view.mat"))
        xs, y = list(m["X"].ravel()), m["label"]
        if sorted(x.shape[1] for x in xs) != [100, 512, 1000, 4096, 4096, 4096]:
            raise ValueError("Incorrect image view widths")
    else:

        def read(suffix):
            key = name + "_" + suffix
            return loadmat(folder / (key + ".mat"))[key]

        xs = [
            read(f)
            for f in (
                ["Timbre", "Thythmic"]
                if name == "emotions"
                else ["Genetic", "Phylogenetic"]
            )
        ]
        y = read("Label")
    if y.shape != SIZES[name] or any(x.shape[0] != len(y) for x in xs):
        raise ValueError("Unexpected dataset size")
    if not np.isin(y, [-1, 0, 1]).all():
        raise ValueError("Missing or invalid ground truth")
    return xs, (y > 0).astype(float)


@dataclass
class Trial:
    raw: list
    y: np.ndarray
    ox: np.ndarray
    oy: np.ndarray
    train: np.ndarray
    ids: np.ndarray

    @property
    def hidden(self):
        return self.train[:, None] & ~self.oy

    @property
    def holdout(self):
        return np.broadcast_to(~self.train[:, None], self.y.shape)

    @property
    def weak(self):
        return np.where(self.oy, self.y, np.nan)


def view_mask(n, m, r, rng):
    """Random per-view masks with exactly floor(r*n) missing and full row coverage."""
    keep = n - int(n * r)
    if not 0 <= r <= 1 or keep * m < n:
        raise ValueError("Missing-view rate is infeasible")
    ox = np.zeros((n, m), dtype=bool)
    for v in rng.permutation(m):
        ox[rng.choice(n, keep, replace=False), v] = True
    degree = ox.sum(axis=1)
    for i in np.flatnonzero(degree == 0):
        j = rng.choice(np.flatnonzero(degree > 1))
        v = rng.choice(np.flatnonzero(ox[j]))
        ox[j, v], ox[i, v] = False, True
        degree[j] -= 1
        degree[i] += 1
    return ox


def split(data, seed, r=0.5, s=0.5, train_ratio=0.7, limit=None):
    xs, y = data
    if not (0 <= s < 1 and 0 < train_ratio < 1):
        raise ValueError("Invalid split")
    sample, rows, views, labels = map(
        np.random.default_rng, np.random.SeedSequence(seed).spawn(4)
    )
    ids = (
        np.arange(len(y))
        if limit is None
        else sample.choice(len(y), limit, replace=False)
    )
    n = len(ids)
    train = np.zeros(n, bool)
    train[rows.permutation(n)[: int(train_ratio * n)]] = True
    ox = view_mask(n, len(xs), r, views)
    y = y[ids]
    oy = np.broadcast_to(train[:, None], y.shape).copy()
    for j in range(y.shape[1]):
        for val in (0, 1):
            pool = np.flatnonzero(train & (y[:, j] == val))
            oy[labels.permutation(pool)[: int(len(pool) * s)], j] = False
    return Trial([x[ids] for x in xs], y, ox, oy, train, ids)
