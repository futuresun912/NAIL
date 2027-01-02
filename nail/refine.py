"""Observed-only kernels and shared Cholesky solves for NAIL."""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from .start import Prepared, read_labels


@lru_cache(maxsize=4)
def _projection(d, h, dtype):
    # Fixed signed projection independent of row order and data.
    j = np.arange(1, d + 1, dtype=float)[:, None]
    v = np.arange(1, h + 1, dtype=float)
    signs = np.sign(
        np.sin(j * (v * 1.61803398875 + 0.37) + j * j * 0.13579 + v * v * 0.31831)
    )
    return signs.astype(dtype) / np.sqrt(h).astype(dtype)


def project(a, h):
    return a @ _projection(a.shape[1], h, a.dtype)


def _observed_copy(x, ix, dtype):
    """Private C-order array, bounding the temporary when conversion is needed."""
    if x.dtype == dtype or len(ix) * x.shape[1] < 262144:
        return np.asarray(x[ix], order="C", dtype=dtype)
    a = np.empty((len(ix), x.shape[1]), dtype=dtype)
    step = max(1, 131072 // x.shape[1])
    for i in range(0, len(ix), step):
        a[i : i + step] = x[ix[i : i + step]]
    return a


def _submatrix(a, rows, cols):
    """Gather a dense submatrix from nonnegative, in-range index arrays."""
    if isinstance(a, _TwoViews):
        return a.gather(rows, cols)
    if not a.flags.c_contiguous or len(rows) * len(cols) < 65536:
        return a[np.ix_(rows, cols)]
    out = np.empty((len(rows), len(cols)), dtype=a.dtype)
    data = a.ravel()
    # All indices originate from flatnonzero. Using clip here only avoids
    # np.take's extra output buffer for the default raise mode.
    for i in range(0, len(rows), 64):
        ids = rows[i : i + 64, None] * a.shape[1] + cols
        np.take(data, ids, out=out[i : i + 64], mode="clip")
    return out


def _alignment(kernel, labels):
    """Cosine between off-diagonals of the feature and label Gram matrices."""
    diagonal = np.diag(kernel)
    xnorm = max(1e-12, np.vdot(kernel, kernel) - np.sum(diagonal**2))
    # T = labels @ labels.T vanishes on every entirely unlabeled row.
    # With few labels the trace identities avoid materializing T altogether.
    if labels.shape[1] * 8 < len(labels):
        zz = labels.T @ labels
        d = np.einsum("ij,ij->i", labels, labels)
        ynorm = np.vdot(zz, zz) - np.vdot(d, d)
        if ynorm > 1e-10 * np.vdot(zz, zz):
            cross = np.vdot(labels, kernel @ labels) - diagonal @ d
            return cross / (np.sqrt(xnorm * ynorm) + 1e-12)
    # Also handles degenerate inputs without subtracting nearly equal terms.
    take = np.flatnonzero(labels.any(1))
    if len(take) < 2:
        return 0.0
    if 4 * len(take) < 3 * len(labels):
        labels = labels[take]
        kernel = _submatrix(kernel, take, take)
    t = labels @ labels.T
    np.fill_diagonal(t, 0.0)
    return np.vdot(kernel, t) / (np.sqrt(xnorm * np.vdot(t, t)) + 1e-12)


class _TwoViews:
    """Gather and normalize only the blocks used in the two-view Schur solve."""

    def __init__(self, rows, parts, ox, rel):
        self.blocks = []
        scale = np.sqrt(ox @ rel)
        for ix, w, g in zip(rows, rel, parts):
            lookup = np.full(len(ox), -1, dtype=np.intp)
            lookup[ix] = np.arange(len(ix))
            self.blocks.append((lookup, g, w, scale[ix]))

    def gather(self, rows, cols):
        # Exclusive rows need just one view. Bridge rows may need both.
        result = None
        for lookup, block, weight, scale in self.blocks:
            r, c = lookup[rows], lookup[cols]
            i, j = np.flatnonzero(r >= 0), np.flatnonzero(c >= 0)
            if not i.size or not j.size:
                continue
            r, c = r[i], c[j]
            part = _submatrix(block, r, c)
            part *= weight
            part /= scale[r, None]
            part /= scale[c]
            if result is None and i.size == len(rows) and j.size == len(cols):
                result = part
            else:
                if result is None:
                    result = np.zeros((len(rows), len(cols)))
                result[np.ix_(i, j)] += part
        return result if result is not None else np.zeros((len(rows), len(cols)))


class _RidgeBlocks:
    """Store only K[seen,seen], K[~seen,seen] and the original diagonal."""

    def __init__(self, rows, parts, ox, rel, seen, *, upper=False):
        self.seen = seen
        n = len(ox)
        size = np.count_nonzero(seen)
        order = np.r_[np.flatnonzero(seen), np.flatnonzero(~seen)]
        rank = np.empty(n, dtype=np.intp)
        rank[order] = np.arange(n)
        K = np.zeros((n, size))
        flat = K.ravel()
        diag = np.zeros(n)
        for v, (ix, w, g) in enumerate(zip(rows, rel, parts)):
            diag[ix] += w * g.diagonal()
            target = np.flatnonzero(seen[ix])
            if not target.size:
                continue
            r = rank[ix]
            cols = r[target]
            if upper:
                # The Cholesky solver reads only the upper half of train
                # (it factors the transpose). Retain the full test block.
                for train, group in [
                    (True, target),
                    (False, np.flatnonzero(~seen[ix])),
                ]:
                    for i in range(0, len(group), 64):
                        rr = group[i : i + 64]
                        start = i if train else 0
                        ids = r[rr, None] * size + cols[start:]
                        part = g[rr[:, None], target[start:]]
                        part *= w
                        if v == 0:
                            flat[ids] = part
                        else:
                            flat[ids] += part
                continue
            for i in range(0, len(ix), 128):
                ids = r[i : i + 128, None] * size + cols
                weighted = np.take(g[i : i + 128], target, axis=1, mode="clip")
                weighted *= w
                if v == 0:
                    flat[ids] = weighted
                else:
                    flat[ids] += weighted
        scale = np.sqrt(ox @ rel)
        self._diagonal = diag / scale / scale
        scale = scale[order]
        for i in range(0, n, 64):
            start = i if upper and i + 64 <= size else 0
            block = K[i : i + 64, start:]
            block /= scale[i : i + 64, None]
            block /= scale[start:size]
        self.train = K[:size]
        self.holdout = K[size:]

    def diagonal(self):
        return self._diagonal


def _fuse(rows, parts, ox, rel):
    """Scatter each observed block into the joint, row-normalized kernel."""
    n = len(ox)
    K = np.zeros((n, n))
    scale = np.sqrt(ox @ rel)
    # For two views with little overlap, normalize in the smaller blocks.
    # Pairs without a shared view stay zero and need no division.
    by_view = len(rows) == 2 and np.count_nonzero(ox.all(1)) * 10 < n
    # Each index is unique within its view. Reuse one small block of
    # flat indices for the read and write, with no gather on the first view.
    flat = K.ravel()
    for v, (ix, w, g) in enumerate(zip(rows, rel, parts)):
        if by_view:
            local = scale[ix]
        for i in range(0, len(ix), 64):
            ids = ix[i : i + 64, None] * n + ix
            weighted = g[i : i + 64] * w
            if by_view:
                weighted /= local[i : i + 64, None]
                weighted /= local
            if v == 0:
                flat[ids] = weighted
            else:
                flat[ids] += weighted
    if by_view:
        return K
    for i in range(0, n, 64):
        block = K[i : i + 64]
        block /= scale[i : i + 64, None]
        block /= scale
    return K


def _centered_rbf(a, *, compose=False):
    """Form normalized centered RBF similarities without a second dense float64 buffer."""
    G = a @ a.T
    d = np.diag(G).astype(float)
    # Reuse double precision Gram storage. For float32 inputs promote
    # directly into each output tile so no full-size copy is needed.
    dist = np.empty(G.shape) if G.dtype != np.float64 else G
    for i in range(0, len(d), 64):
        tile = dist[i : i + 64]
        np.multiply(G[i : i + 64], -2, out=tile, dtype=float)
        tile += d[i : i + 64, None] + d
        np.maximum(tile, 0, out=tile)
    del G
    np.fill_diagonal(dist, 0.0)
    negative_width = -max(dist.mean(), 1e-8)
    for i in range(0, len(d), 64):
        tile = dist[i : i + 64]
        tile /= negative_width
        np.exp(tile, out=tile)
    if compose:
        # For a unit-diagonal RBF E, centering leaves squared distances
        # 2*(1-E) unchanged. Scale cancels against the second bandwidth.
        # Combining the two 1e-8 floors gives 1e-16/2 before rescaling.
        dist -= 1.0
        dist /= max(-dist.mean(), 5e-17)
        np.exp(dist, out=dist)
    return _center_scale(dist)


def _composed_rbf(block, *, _consume=False):
    """Apply an RBF to distances in a centered view's kernel space.

    Centering does not change pairwise distances, and scaling cancels in
    the ratio to the mean. Reuse the view Gram product. Only disposable
    kernels can be overwritten, and their diagonals must be copied first.
    """
    d = block.diagonal().copy()
    dist = block if _consume else np.empty_like(block)
    for i in range(0, len(d), 64):
        tile = dist[i : i + 64]
        np.multiply(block[i : i + 64], -2.0, out=tile)
        tile += d[i : i + 64, None] + d
        np.maximum(tile, 0, out=tile)
    dist /= -max(dist.mean(), 1e-8)
    np.exp(dist, out=dist)
    return _center_scale(dist)


def _center_scale(K):
    """Center in place and normalize the average diagonal."""
    mean = K.mean(0)
    adjustment = mean.mean() - mean
    scale = max((np.diag(K) + adjustment - mean).mean(), 1e-8)
    for i in range(0, len(K), 64):
        tile = K[i : i + 64]
        tile += adjustment[i : i + 64, None]
        tile -= mean
        tile /= scale
    return K


def prepare_blocks(
    xs,
    ox,
    width=50,
    noise=None,
    *,
    fourth_root=False,
    skip_empty=False,
    _compose=False,
    _fast=False,
):
    """Compute label-independent view kernels once for a fixed feature mask.

    Create a new object if row order, features, observation mask, projection
    width, histogram embedding or noise change. No label counts or
    alignments are cached. skip_empty omits all-zero columns from dense
    products while keeping the original projection coordinates.
    """
    if not all(
        isinstance(flag, (bool, np.bool_)) for flag in (fourth_root, skip_empty)
    ):
        raise ValueError("Expected Boolean histogram options")
    ox = np.asarray(ox)
    if ox.ndim != 2 or not np.isin(ox, [0, 1]).all():
        raise ValueError("Expected binary sample by view mask")
    if not isinstance(width, (int, np.integer)) or width < 1:
        raise ValueError("Projection width must be a positive integer")
    n, m = ox.shape
    if min(n, m) < 1 or m != len(xs) or not ox.any(0).all() or not ox.any(1).all():
        raise ValueError("Require one observed view per sample and one sample per view")
    rng = np.random.default_rng(noise) if noise is not None else None

    parts = []
    rows = []
    views = []
    for v, x in enumerate(xs):
        if x.ndim != 2 or len(x) != n or x.shape[1] == 0:
            raise ValueError("Misaligned views")
        ix = np.flatnonzero(ox[:, v])
        wide = x.shape[1] > 128
        # Integer indexing creates a private copy, so in-place preprocessing is safe.
        a = _observed_copy(x, ix, np.float32 if wide else np.float64)
        if not np.isfinite(a).all():
            raise ValueError("Non-finite observed entries")
        if (wide or m >= 4) and a.min() >= 0:
            if fourth_root:
                np.sqrt(a, out=a)
            a /= np.maximum(a.sum(1, keepdims=True), 1.0e-12)
            np.sqrt(a, out=a)
            a -= a.mean(0)
        else:
            a = ((a - a.mean(0)) / np.maximum(a.std(0), 1.0e-8)).clip(-4, 4)
        if rng is not None:
            z = rng.normal(0.0128, np.sqrt(0.9596), a.shape)
            a = z if v == 0 else a + z
        # In high-dimensional histograms many bins are empty in every
        # observed row. Only drop exact zeros and only when worth a copy.
        columns = None
        if skip_empty and wide:
            active = np.flatnonzero(np.any(a, axis=0))
            if 0 < 8 * active.size <= 7 * a.shape[1]:
                columns = active
                a = np.take(a, columns, axis=1, mode="clip")
        K = _centered_rbf(a, compose=_compose and _fast)
        if _compose and not _fast:
            # A single ranking fit can discard each original immediately.
            K = _composed_rbf(K, _consume=True)
        parts.append(K)
        if wide:
            dim = x.shape[1]
            signs = _projection(dim, min(width, dim), a.dtype)
            if columns is not None:
                signs = signs[columns]
            a = (a @ signs).astype(float)
        a = (a - a.mean(0)) / np.maximum(a.std(0), 1e-8)
        views.append(np.ascontiguousarray(0.5 + np.clip(a, -3, 3) / 6))
        rows.append(ix)
    return ViewBlocks(ox.astype(bool, copy=True), rows, views, parts)


@dataclass(frozen=True)
class ViewBlocks:
    """Preprocessed view blocks for one set of observed feature rows."""

    ox: np.ndarray
    rows: list
    views: list
    parts: list

    def combine(
        self, weak, *, adaptive=True, sharpen=False, _compact=False, _upper=False
    ):
        """Recompute weights and a fresh fused kernel for the supplied labels."""
        weak = np.asarray(weak, float)
        n, m = self.ox.shape
        if weak.ndim != 2 or len(weak) != n:
            raise ValueError("Misaligned labels")
        y, known, prior = read_labels(weak)
        if adaptive:
            target = (y - prior) * known / np.sqrt(prior * (1 - prior) + 0.03)
            alignment = [
                _alignment(g, target[ix]) for g, ix in zip(self.parts, self.rows)
            ]
            strength = np.maximum(alignment, 0)
            rel = strength + 0.5 * strength.mean() + 0.001
        else:
            rel = np.ones(m)
        rel /= rel.sum()
        if sharpen and m >= 4:
            rel = rel**4
            rel /= rel.sum()
        fuse = _fuse
        # Bound the number of supervised bridge rows to guarantee
        # the block solve path. The multiview path stores the diagonal separately.
        if (
            _compact
            and m == 2
            and len(prior) <= 16
            and 10 * np.count_nonzero(self.ox.all(1)) < known.any(1).sum()
        ):
            fuse = _TwoViews
        if _compact and m > 2 and not known.any(1).all():
            kernel = _RidgeBlocks(
                self.rows, self.parts, self.ox, rel, known.any(1), upper=_upper
            )
        else:
            kernel = fuse(self.rows, self.parts, self.ox, rel)
        return Prepared(self.rows, self.views, kernel, n), rel


def prepare_views(
    xs,
    ox,
    weak,
    adaptive=True,
    width=50,
    noise=None,
    *,
    sharpen=False,
    _compact=False,
    fourth_root=False,
    skip_empty=False,
    _compose=False,
    _fast=False,
):
    """Return observed descriptors, a fused row kernel and view weights.

    The private compact flag is reserved for internal ridge fits. Other
    callers retain a dense similarity matrix supporting arbitrary indexing.
    """
    blocks = prepare_blocks(
        xs,
        ox,
        width=width,
        noise=noise,
        fourth_root=fourth_root,
        skip_empty=skip_empty,
        _compose=_compose,
        _fast=_fast,
    )
    return blocks.combine(
        weak, adaptive=adaptive, sharpen=sharpen, _compact=_compact, _upper=_fast
    )


def feature_residual(prep, weak, ridge=8.0, *, imputed=None, _consume=False):
    """Solve the shared ridge system. With two views use an exact Schur
    complement when few rows connect the view-specific training blocks.

    _consume is for a single-use compact fit. In that case the packed
    training block doubles as Cholesky storage. Its original diagonal
    remains available for the leverage correction.
    """
    if not np.isfinite(ridge) or ridge <= 0:
        raise ValueError("Positive ridge required")
    # read_labels allocates a fresh binary array. Reuse it for the RHS.
    right, obs, prior = read_labels(weak)
    seen = obs.any(1)
    K = prep.similarity
    obs_rows = np.flatnonzero(seen)
    right -= prior
    if imputed is not None:
        # A conditional estimate replaces the zero residual for unknown
        # entries. Keep the observed right-hand side exactly unchanged.
        if imputed.shape != right.shape or not np.isfinite(imputed).all():
            raise ValueError("Expected finite conditional residuals matching labels")
        np.copyto(right, imputed, where=~obs)
    else:
        right *= obs
    packed = isinstance(K, _RidgeBlocks)
    if packed and not np.array_equal(seen, K.seen):
        raise ValueError("Rebuild the compact kernel when labeled rows change")
    if packed and K.train is None:
        raise ValueError("Rebuild the compact kernel after a single-use solve")

    def ridge_block(ix, rhs):
        if not packed:
            A = _submatrix(K, ix, ix)
        elif _consume:
            A, K.train = K.train, None
        else:
            A = K.train.copy()
        A.flat[:: len(A) + 1] += ridge
        # The transpose is Fortran-contiguous and can be overwritten in place.
        factor = cho_factor(A.T, lower=True, check_finite=False, overwrite_a=True)
        return cho_solve(factor, rhs, check_finite=False)

    # K_LL coef = right - ridge * coef. Form explicit kernel products
    # only for rows without observed labels (L indexes rows with labels).
    bridge = obs_rows
    if len(prep.rows) == 2:
        bridge = np.intersect1d(prep.rows[0], prep.rows[1], assume_unique=True)
        bridge = bridge[seen[bridge]]
    if len(bridge) * 10 < len(obs_rows):
        correction = np.zeros_like(right)
        # The two exclusive blocks have no common view, so their
        # cross-kernel is exactly zero. Only the bridge couples them.
        schur = _submatrix(K, bridge, bridge) + ridge * np.eye(len(bridge))
        rhs = right[bridge].copy()
        solved = []
        for rows in prep.rows:
            ix = np.setdiff1d(rows[seen[rows]], bridge, assume_unique=True)
            if not ix.size:
                continue
            B = _submatrix(K, ix, bridge)
            result = ridge_block(ix, np.column_stack([right[ix], B]))
            P, Q = result[:, : right.shape[1]], result[:, right.shape[1] :]
            schur -= B.T @ Q
            rhs -= B.T @ P
            solved.append((rows, ix, P, Q))
        shared = np.linalg.solve(schur, rhs) if bridge.size else rhs
        if bridge.size:
            correction[bridge] = right[bridge] - ridge * shared
            correction[~seen] = _submatrix(K, np.flatnonzero(~seen), bridge) @ shared
        for rows, ix, P, Q in solved:
            coef = P - Q @ shared
            correction[ix] = right[ix] - ridge * coef
            out = rows[~seen[rows]]
            correction[out] += _submatrix(K, out, ix) @ coef
    else:
        rhs = right[seen]
        coef = ridge_block(obs_rows, rhs)
        correction = right
        correction[seen] = rhs - ridge * coef
        test = K.holdout if packed else _submatrix(K, np.flatnonzero(~seen), obs_rows)
        correction[~seen] = test @ coef
        if packed and _consume:
            K.holdout = None
    if imputed is None:
        correction *= seen.sum() / np.maximum(obs.sum(0), 1)
    return correction, prior


def _observed_counts(y, obs):
    # Unlabeled rows contribute nothing. Each binary dot product is a count
    # bounded by the number of rows, exactly representable up to 2**24.
    ix = np.flatnonzero(obs.any(1))
    pos = _observed_copy(y, ix, np.float32)
    mask = _observed_copy(obs, ix, np.float32)
    # Restore double precision before smoothing or any other arithmetic.
    return (
        (pos.T @ pos).astype(float),
        (pos.T @ mask).astype(float),
        (mask.T @ mask).astype(float),
    )


def estimates(weak):
    y, obs, prior = read_labels(weak)
    if len(prior) > 32 and len(obs) <= 2**24:
        joint, present, count = _observed_counts(y, obs)
        known = obs.astype(float)
    else:
        known = obs.astype(float)
        joint = y.T @ y
        present = y.T @ known
        count = known.T @ known
    return y, known, prior, joint, present, count


def _association(terms, shrink, reg):
    _, known, prior, joint, present, count = terms
    delta = (joint + shrink * prior) / (present + shrink) - (
        present.T - joint + shrink * prior
    ) / (count - present + shrink)
    np.fill_diagonal(delta, 0)
    return delta, 1 + reg * (known @ np.abs(delta))


def association_map(weak, shrink=6.0, reg=0.25):
    """Return label effects and per-entry divisors reusable for this weak matrix."""
    return _association(estimates(weak), shrink, reg)


def assoc(weak, f, shrink=6.0, reg=0.25, sub=0):
    """Estimate shrunken pairwise label effects on jointly observed entries."""
    terms = estimates(weak)
    y, known, prior = terms[:3]
    delta, denom = _association(terms, shrink, reg)
    return (((y - prior - sub * f) * known) @ delta) / denom


def conditional(weak, f, shrink=0.2, sub=0):
    y, obs, prior = read_labels(weak)
    known = obs.astype(float)
    count = known.T @ known
    cov = ((y - prior) * known).T @ ((y - prior) * known) / np.maximum(count, 1)
    d = np.sqrt(np.maximum(np.diag(cov), 0.01))
    corr = cov / d[:, None] / d
    np.fill_diagonal(corr, 1.0)
    e, V = np.linalg.eigh(corr)
    A = V @ np.diag(np.maximum(e, 0.01)) @ V.T + np.eye(len(e)) * shrink
    residual = ((y - prior - sub * f) * known) / d
    # Inactive coordinates are an identity block with zero right hand
    # side. Batched solves avoid one Python solver invocation per row.
    z = np.zeros_like(y)
    diag = np.arange(len(d))
    active = np.flatnonzero(known.any(1))
    for start in range(0, len(active), 512):
        rows = active[start : start + 512]
        m = known[rows]
        block = (m[:, :, None] * A) * m[:, None, :]
        block[:, diag, diag] += 1 - m
        b = np.linalg.solve(block, residual[rows, :, None])[..., 0]
        z[rows] = b @ A
    return z * d * (1 - known)


def refined_start(prep, weak, ridge=8.0, use_labels=True):
    """Combine the feature residual and a label correction at each row."""
    f, prior = feature_residual(prep, weak, ridge)
    c = len(prior)
    if not use_labels:
        correction = 0.0
    elif c <= 16:
        correction = conditional(weak, f, 0.1, 0.5)
    elif c <= 32:
        correction = assoc(weak, f, 6.0, 0.25, 0.0)
    else:
        correction = assoc(weak, f, 4.0, 0.05, 0.5)
    return (prior + f + correction).clip(1e-4, 1 - 1e-4)


def refined_options(**overrides):
    """Return the v2 defaults with only the specified fields replaced."""
    from .model import Options

    return Options(**({"mu": 100.0, "iterations": 6, "ridge": 8.0} | overrides))


def fit_refined(xs, weak, ox, options=None, *, residual=1.0, width=50, noise=None):
    """V2 estimator. Observed labels only. Call model.scores() to include offsets."""
    from .model import optimize

    o = options if options is not None else refined_options()
    if o.mode != "enhanced":
        raise ValueError("Use fit() for the paper or bias variants")
    weak = np.asarray(weak, float)
    prep, rel = prepare_views(
        xs,
        ox,
        weak,
        adaptive=o.variant != "uniform",
        width=width,
        noise=noise,
        _compact=True,
    )
    warm = refined_start(prep, weak, o.ridge)
    return optimize(
        prep, weak, o, warm, reliability=rel, residual=residual, canonical=True
    )
