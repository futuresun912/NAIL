"""Observed-only feature preprocessing and optional supervised spectral warm start."""

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.linalg import eigh, solve
from scipy.spatial.distance import cdist

if TYPE_CHECKING:
    from .refine import _RidgeBlocks, _TwoViews


@dataclass
class Prepared:
    rows: list
    views: list
    similarity: "np.ndarray | _TwoViews | _RidgeBlocks | None"
    n: int


def prepare(xs, ox, *, similarity=True, noise=None, max_dim=50):
    """Compress very wide views using observed-row PCA. Preserve nonnegative data."""
    ox = np.asarray(ox)
    if ox.ndim != 2 or not np.isin(ox, [0, 1]).all() or min(ox.shape) < 1:
        raise ValueError("Expected nonempty sample by view binary mask")
    ox = ox.astype(bool, copy=False)
    n, m = ox.shape
    if len(xs) != m or not np.all(ox.any(1)) or not np.all(ox.any(0)):
        raise ValueError("Require at least one view per row and one row per view")
    if any(x.ndim != 2 or len(x) != n or x.shape[1] < 1 for x in xs):
        raise ValueError("Misaligned views")
    rows, views = [], []
    K = np.zeros((n, n)) if similarity else None
    if noise is not None:
        rng = np.random.default_rng(noise)
    for v, x in enumerate(xs):
        idx = np.flatnonzero(ox[:, v])
        a = np.array(x[idx], dtype=float, order="C")
        if not np.isfinite(a).all():
            raise ValueError("Nonfinite observed feature")
        if a.shape[1] > 128:
            # Hellinger embedding for nonnegative histograms.
            if a.min() >= 0:
                a = np.sqrt(a / np.maximum(a.sum(1, keepdims=True), 1e-12))
            a -= a.mean(axis=0)
            gram = a @ a.T
            if similarity:
                d = np.diag(gram)
                dist = np.maximum(d[:, None] + d - 2 * gram, 0)
                K[np.ix_(idx, idx)] += np.exp(-dist / max(np.median(dist), 1e-9))
            h = min(max_dim, len(a), a.shape[1])
            e, u = eigh(
                gram, subset_by_index=(len(a) - h, len(a) - 1), check_finite=False
            )
            a = u * np.sqrt(e.clip(min=0))
        else:
            a = ((a - a.mean(0)) / np.maximum(a.std(0), 1e-8)).clip(-4, 4)
            if noise is not None:
                z = rng.normal(0.0128, np.sqrt(0.9596), a.shape)
                if v == 0:
                    a = z
                elif v == 1:
                    a += z
            if similarity:
                dist = cdist(a, a, metric="sqeuclidean")
                K[np.ix_(idx, idx)] += np.exp(-dist / max(np.median(dist), 1e-9))
        # Bounded, common scale with no dependence on missing rows.
        a = (a - a.mean(0)) / np.maximum(a.std(0), 1e-8)
        views.append(np.ascontiguousarray(0.5 + np.clip(a, -3, 3) / 6))
        rows.append(idx)
    if similarity:
        scale = np.sqrt(ox.sum(1))
        K /= scale[:, None] * scale
    return Prepared(rows, views, K, n)


def read_labels(weak):
    if weak.ndim != 2 or weak.shape[1] == 0:
        raise ValueError("Expected a sample-by-label matrix with at least one column")
    obs = ~np.isnan(weak)
    # Avoid copying observed entries into a separate vector for validation.
    if np.any(obs & (weak != 0) & (weak != 1) & (weak != -1)):
        raise ValueError("Use 0/1 or -1/+1, with NaN for missing labels")
    if not obs.any():
        raise ValueError("No observed labels")
    y = (weak > 0).astype(float)
    prior = (y.sum(0) + 0.5) / (obs.sum(0) + 1)
    return y, obs, prior


def warm_scores(prep, weak, ridge=1.5, use_labels=True):
    """Estimate a probability matrix for initialization. No evaluation masks needed."""
    y, obs, prior = read_labels(weak)
    K = prep.similarity
    if K is None:
        raise ValueError("Prepare with similarity=True for supervised initialization")
    _n, c = y.shape
    seen = obs.any(1)
    # For small c, solve one KRR per observed subset. For many labels, use a
    # shared regularized system and center missing residuals at zero.
    residual = (y - prior) * obs
    p = np.zeros_like(y)
    if c <= 16:
        for j in range(c):
            ix = np.flatnonzero(obs[:, j])
            if not len(ix):
                continue
            A = K[np.ix_(ix, ix)]
            A.flat[:: len(ix) + 1] += ridge
            p[:, j] = K[:, ix] @ solve(
                A, residual[ix, j], assume_a="pos", check_finite=False
            )
    else:
        A = K[np.ix_(seen, seen)]
        A.flat[:: len(A) + 1] += ridge
        p = K[:, seen] @ solve(A, residual[seen], assume_a="pos", check_finite=False)
        p *= seen.sum() / np.maximum(obs.sum(0), 1)
    p += prior
    if use_labels:
        # Shrink pairwise conditional effects estimated only on jointly known
        # entries. A positive and an observed negative have opposite effects.
        known = obs.astype(float)
        joint = y.T @ y
        present = y.T @ known
        joint_n = known.T @ known
        shrink = 6.0
        delta = (joint + shrink * prior) / (present + shrink) - (
            present.T - joint + shrink * prior
        ) / (joint_n - present + shrink)
        np.fill_diagonal(delta, 0.0)
        correction = ((y - p) * obs) @ delta
        p += correction / (1 + 0.25 * np.abs(known @ np.abs(delta)))
    return p.clip(0.0001, 0.9999)
