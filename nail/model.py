"""NAIL factors, masked L2,1 / focal loss, and auto-weighted HSIC.

The extension uses an affine label head. It keeps F nonnegative with row
sum k. Subtracting any row-constant vector from U_y can then be cancelled
exactly by adjusting b. Both centered kernels are invariant to this shift.
"""

from dataclasses import dataclass

import numpy as np
from scipy.linalg import eigh, helmert, solve
from scipy.special import expit, logit

from .start import prepare, read_labels, warm_scores


@dataclass(frozen=True)
class Options:
    kernel: str = "gaussian"
    mode: str = "enhanced"
    lam: float = 1.0
    mu: float = 1.0
    ratio: float = 0.8
    sigma: float = 1.0
    ridge: float = 1.5
    iterations: int = 12
    tol: float = 1e-6
    variant: str = "full"
    seed: int = 0
    joint: bool = False
    balanced: bool = False
    support: bool = False
    context: bool = False
    calibrated: bool = False
    recall: bool = False
    ranking: bool = False
    precision: bool = False
    cardinality: bool = False

    @property
    def uses_precision(self):
        return self.precision or self.cardinality

    @property
    def uses_ranking(self):
        return self.ranking or self.uses_precision

    @property
    def uses_recall(self):
        return self.recall or self.uses_ranking

    @property
    def uses_calibration(self):
        return self.calibrated or self.uses_recall

    @property
    def uses_context(self):
        return self.context or self.uses_calibration

    @property
    def uses_support(self):
        return self.support or self.uses_context

    def __post_init__(self):
        if self.mode not in ("paper", "enhanced", "bias") or self.kernel not in (
            "linear",
            "gaussian",
        ):
            raise ValueError("Unknown mode or kernel")
        if not all(
            isinstance(v, (bool, np.bool_))
            for v in (
                self.joint,
                self.balanced,
                self.support,
                self.context,
                self.calibrated,
                self.recall,
                self.ranking,
                self.precision,
                self.cardinality,
            )
        ):
            raise ValueError(
                "joint, balanced, support, context, calibrated, recall, ranking, precision and cardinality must be Boolean"
            )
        if (
            self.joint or self.balanced or self.uses_support
        ) and self.mode != "enhanced":
            raise ValueError(
                "joint, balanced, support, context, calibrated, recall, ranking, precision and cardinality require enhanced mode"
            )
        variants = ("full", "squared", "no_hsic", "uniform", "bce")
        if self.joint or self.balanced or self.uses_support:
            variants += ("no_bias_scaling", "no_head_scaling")
        if self.uses_support:
            variants += (
                "constant_bias",
                "constant_head",
                "uncapped",
                "squared_uncapped",
            )
        if self.variant not in variants:
            raise ValueError("Unknown ablation")
        vals = np.array(
            [self.lam, self.mu, self.ratio, self.sigma, self.ridge, self.tol]
        )
        if (
            not np.isfinite(vals).all()
            or min(self.lam, self.mu, self.tol) < 0
            or not 0 < self.ratio <= 1
            or min(self.sigma, self.ridge) <= 0
            or not isinstance(self.iterations, (int, np.integer))
            or self.iterations < 1
        ):
            raise ValueError("Invalid parameters")


@dataclass
class Model:
    F: np.ndarray
    U: list
    b: np.ndarray
    alpha: np.ndarray
    beta: np.ndarray
    trace: np.ndarray
    initial: np.ndarray
    offset: np.ndarray | None = None
    reliability: np.ndarray | None = None

    def scores(self):
        z = self.F @ self.U[-1] + self.b
        if self.offset is not None:
            z += self.offset
        return expit(z)


def label_coverage(observed):
    """Return row fractions and their average over supervised rows."""
    rows = observed.mean(axis=1, keepdims=True)
    return rows, rows[rows > 0].mean()


def simplex(x):
    """Project rows onto the nonnegative simplex of mass k."""
    k = x.shape[1]
    # The affine projection already solves the constrained problem for
    # interior rows. Only rows that cross a face need a sort.
    out = x - (x.mean(axis=1, keepdims=True) - 1.0)
    active = (out < 0).any(axis=1)
    if not active.any():
        return out
    x = x[active]
    u = -np.sort(-x, axis=1)
    tau = ((np.cumsum(u, axis=1) - k) / np.arange(1, k + 1)).max(axis=1)
    out[active] = np.maximum(x - tau[:, None], 0.0)
    return out


def latent_dimension(data, labels, ratio):
    width = min([labels] + [x.shape[1] for x in data.views])
    return max(1, int(ratio * width))


def initialize(data, weak, o, warm=None, canonical=False, *, prior=None):
    if prior is None:
        _, _, prior = read_labels(weak)
    n, c = weak.shape
    k = latent_dimension(data, c, o.ratio)
    rng = np.random.default_rng(o.seed)
    if o.mode != "enhanced" or k == 1:
        F = rng.uniform(0.5, 1.5, (n, k))
        if o.mode == "enhanced":
            F = simplex(F)
        U = [rng.uniform(0.5, 1.5, (k, x.shape[1])) * x.mean(0) / k for x in data.views]
        U.append(rng.random((k, c)) / k)
        b = np.zeros(c) if o.mode == "paper" else logit(prior) / 2.7 - F.mean(0) @ U[-1]
        return F, U, b
    # Approximate warm logits in k-1 contrasts of a k-component simplex.
    if warm is None:
        warm = warm_scores(data, weak, o.ridge)
    if warm.shape != weak.shape or not np.isfinite(warm).all():
        raise ValueError("Invalid initialization matrix")
    z = logit(0.02 + 0.96 * warm) / 2.7
    b = z.mean(0)
    z -= b
    _, v = eigh(z.T @ z, subset_by_index=(c - k + 1, c - 1))
    if canonical:
        largest = v[np.argmax(np.abs(v), axis=0), np.arange(k - 1)]
        v *= np.where(largest >= 0, 1.0, -1.0)
    basis = helmert(k).T @ v.T
    raw = z @ basis.T
    scale = max(np.quantile(-raw, 0.999), 1e-4)
    F = simplex(1 + raw / scale)
    U = []
    for idx, x in zip(data.rows, data.views):
        f = F[idx]
        # Tikhonov warm start with the constant reconstruction as prior.
        penalty = len(f) * 0.08
        A = f.T @ f + penalty * np.eye(k)
        u = solve(A, f.T @ x + penalty * x.mean(0) / k, assume_a="pos")
        U.append(np.maximum(u, 0))
    U.append(basis * scale)
    return F, U, b


def hsic(U, beta, o, grad=True):
    """Ordered HSIC sum and gradients. Reuse one Gram per head."""
    k = len(U[0])
    m = len(U)
    if k == 1 or o.mu == 0 or o.variant == "no_hsic":
        return 0.0, np.zeros((m, m)), [0.0] * m
    kernels, centered = [], []
    for u in U:
        g = u @ u.T
        if o.kernel == "gaussian":
            d = np.diag(g)
            g = np.exp(-np.maximum(d[:, None] + d - 2 * g, 0) / (2 * o.sigma**2))
        kernels.append(g)
        a = g.mean(0)
        centered.append((g - a - a[:, None] + a.mean()).ravel())
    C = np.stack(centered)
    S = (C @ C.T) / (k - 1) ** 2
    np.fill_diagonal(S, 0.0)
    val = o.mu * np.sum(beta * S)
    gradients = []
    if grad:
        B = (o.mu / (k - 1) ** 2) * ((beta + beta.T) @ C)
        for u, g, q in zip(U, kernels, B):
            t = q.reshape(k, k)
            if o.kernel == "linear":
                du = 2 * t @ u
            else:
                w = t * g
                du = (2 / o.sigma**2) * (w @ u - w.sum(1, keepdims=True) * u)
            gradients.append(du)
    return val, S, gradients


def weights(J, S, data, o):
    m = len(J)
    if o.variant == "uniform":
        return np.ones(m) / m, (1 - np.eye(m + 1)) / np.sqrt(m)
    if o.mode == "paper":
        a = np.maximum(J, 1e-12) ** 2
    else:
        scale = np.array([len(x) * np.sqrt(x.shape[1]) for x in data.views])
        if o.variant in ("squared", "squared_uncapped"):
            scale = np.array([x.size for x in data.views])
        a = np.maximum(J / scale, 1e-7) ** -2
    R = S.clip(min=0)
    norms = np.linalg.norm(R, axis=1, keepdims=True)
    beta = np.divide(
        R, norms, out=(1 - np.eye(m + 1)) / np.sqrt(m), where=norms > 1e-14
    )
    return a / a.sum(), beta


def support_design(warm, prior, coverage, *, context=False):
    """Fixed bias basis and positive mapping multipliers for sparse labels."""
    strength = min(1.0, 4.0 * (1.0 - coverage) ** 2)
    if context:
        # Retain a smaller common shift at high missingness. Larger
        # contrasts let a coefficient move likely positives independently.
        basis = 1.0 - strength * (0.25 + 16 * warm)
        head = 3.0 / np.sqrt(np.maximum(prior, 1 / 4096))
        return basis, 1.0 + strength * (head - 1.0)
    basis = 1.0 - (8.0 * strength) * warm
    multipliers = 1.0 + strength * (1.0 / np.sqrt(np.maximum(prior, 1 / 4096)) - 1.0)
    return basis, multipliers


def objective(
    data,
    sign,
    factors,
    alpha,
    beta,
    o,
    grad=True,
    offset=None,
    label_indices=None,
    bias_basis=None,
):
    F, U, b = factors
    J = np.empty(len(data.rows))
    gF, gU = (np.zeros_like(F), []) if grad else (None, None)
    for v, (idx, x) in enumerate(zip(data.rows, data.views)):
        f = F[idx]
        R = f @ U[v] - x
        sq = np.einsum("ij,ij->i", R, R)
        if o.variant in ("squared", "squared_uncapped"):
            J[v] = sq.sum()
            if grad:
                R *= 2 * np.sqrt(alpha[v])
        else:
            norm = np.sqrt(sq + 1e-16)
            J[v] = norm.sum()
            if grad:
                R *= (np.sqrt(alpha[v]) / norm)[:, None]
        if grad:
            gF[idx] += R @ U[v].T
            gU.append(f.T @ R)
    z = F @ U[-1] + b
    if offset is not None:
        z += offset
    if label_indices is None:
        label_indices = np.flatnonzero(sign)
    y = sign.ravel()[label_indices]
    scores = z.ravel()[label_indices]
    if o.variant in ("squared", "squared_uncapped"):
        p = expit(scores)
        err = p - (y > 0)
        label = o.lam * np.dot(err, err)
        if grad:
            dz = 2 * o.lam * err * p * (1 - p)
    else:
        margin = y * scores
        logq = np.minimum(margin, 0) - np.log1p(np.exp(-np.abs(margin)))
        r = -np.expm1(logq)
        gamma = 0 if o.variant == "bce" else 2
        w = 0.5 * o.lam * (r * r if gamma else np.ones_like(r))
        label = -np.dot(w, logq)
        if grad:
            dz = w * y * (gamma * np.exp(logq) * logq - r)
    h, S, dU = hsic(U, beta, o, grad)
    total = np.sqrt(alpha) @ J + label + h
    if not grad:
        return total, J, S, None
    D = np.zeros(z.shape, dtype=z.dtype)
    D.ravel()[label_indices] = dz
    gF += D @ U[-1].T
    gU.append(F.T @ D)
    gU = [x + y for x, y in zip(gU, dU)]
    # With a fixed basis, the free coefficient changes logits by
    # basis * delta. The observed loss still uses the unmodified scores.
    gb = D.sum(0) if bias_basis is None else np.einsum("ij,ij->j", D, bias_basis)
    if o.mode == "paper":
        gb = np.zeros_like(b)
    return total, J, S, (gF, gU, gb)


def optimize(
    data,
    weak,
    o=Options(),
    warm=None,
    *,
    reliability=None,
    residual=0.0,
    canonical=False,
    _initial_factors=None,
):
    """Block-scaled projected gradient with a joint Armijo acceptance test."""
    y, obs, prior = read_labels(weak)
    if len(weak) != data.n:
        raise ValueError("Misaligned labels")
    if warm is not None:
        warm = np.asarray(warm, float)
        if (
            warm.shape != weak.shape
            or not np.isfinite(warm).all()
            or np.any((warm < 0) | (warm > 1))
        ):
            raise ValueError("Warm start must contain one probability per label entry")
    if o.uses_support and warm is None:
        raise ValueError("Use fit_transfer or supply a warm start for support mode")
    sign = (2 * y - 1) * obs
    if _initial_factors is None:
        F, U, b = initialize(data, weak, o, warm, canonical, prior=prior)
    else:
        # Internal paired fits share only the read-only initial point.
        # Each accepted step allocates its own F, U and b.
        F, U, b = _initial_factors
    initial_logits = F @ U[-1] + b
    offset = None
    if residual:
        if o.mode != "enhanced" or warm is None or not 0 <= residual <= 1:
            raise ValueError(
                "Residual requires a supervised start and weight in [0, 1]"
            )
        offset = residual * (logit(0.02 + 0.96 * warm) / 2.7 - initial_logits)
        initial_logits += offset
    initial = expit(initial_logits)
    label_indices = np.flatnonzero(sign)
    n, k = F.shape
    m = len(data.views)
    alpha, beta = np.ones(m) / m, (1 - np.eye(m + 1)) / np.sqrt(m)
    if reliability is not None and o.variant != "uniform":
        reliability = np.asarray(reliability, float)
        if (
            reliability.shape != (m,)
            or not np.isfinite(reliability).all()
            or (reliability <= 0).any()
        ):
            raise ValueError("Expected strictly positive reliability per view")
        alpha = reliability / reliability.sum()
    # Use the same large-label regime as the evidence initializer. Scale
    # directions only. The loss and the Armijo derivative use raw gradients.
    rescale = (o.joint or o.balanced or o.uses_support) and len(prior) > 32
    bias_limit = None
    basis = head_scale = None
    if rescale and (o.balanced or o.uses_support):
        # Ignore rows without supervision, including transductive holdouts.
        _, coverage = label_coverage(obs)
        if o.variant not in ("uncapped", "squared_uncapped"):
            bias_limit = 0.04 * coverage * np.sqrt(len(prior))
        if o.uses_support:
            basis, head_scale = support_design(
                warm, prior, coverage, context=o.uses_context
            )
            if o.variant == "constant_bias":
                basis = None
            if o.variant == "constant_head":
                head_scale = None
            if basis is not None and offset is None:
                offset = np.zeros_like(warm)
    bias_scale = None
    if rescale and o.variant != "no_bias_scaling":
        bias_scale = 1.0 / (prior * (1 - prior))
        bias_scale /= bias_scale.mean()
    step = 1.0
    trace = []
    for _ in range(o.iterations):
        base, _J, _S, (gF, gU, gb) = objective(
            data, sign, (F, U, b), alpha, beta, o, True, offset, label_indices, basis
        )
        # Per-block bounds rescale sample and mapping updates. Center the
        # contrast directions before the step to avoid wasting the bias.
        if o.mode == "enhanced":
            gF -= gF.mean(1, keepdims=True)
            gU[-1] -= gU[-1].mean(0)
        scale = max(
            0.1,
            sum(np.sqrt(a) * np.sum(u * u) for a, u in zip(alpha, U))
            + o.lam * 0.25 * np.sum(U[-1] ** 2),
        )
        df = gF / scale
        du = [
            g / (max(len(rows) * k * np.sqrt(w), 1.0))
            for rows, w, g in zip(data.rows, alpha, gU)
        ]
        du.append(gU[-1] / max(0.25 * o.lam * n * k, 1.0))
        db = gb / max(0.25 * o.lam * n, 1.0)
        if bias_scale is not None:
            db *= bias_scale
        if bias_limit is not None:
            # A common scale preserves the descent direction for every loss.
            norm = np.linalg.norm(db)
            if norm > bias_limit:
                db *= bias_limit / norm
        if rescale and o.variant != "no_head_scaling":
            # gU[-1] has no constant component after centering.
            du[-1] *= k
            if head_scale is not None:
                du[-1] *= head_scale
        for attempt in range(28):
            ft = F - step * df
            ft = simplex(ft) if o.mode == "enhanced" else ft.clip(min=0)
            ut = [np.maximum(u - step * d, 0) for u, d in zip(U[:-1], du)]
            label = U[-1] - step * du[-1]
            ut.append(label if o.mode == "enhanced" else label.clip(min=0))
            bt = b - step * db
            ot = offset
            if basis is not None:
                # Together b and the offset apply -step * db * basis.
                ot = offset - (step * db) * (basis - 1.0)
            dot = np.sum(gF * (ft - F)) + gb @ (bt - b)
            dot += sum(np.sum(g * (v - u)) for g, v, u in zip(gU, ut, U))
            value, j, s, _ = objective(
                data, sign, (ft, ut, bt), alpha, beta, o, False, ot, label_indices
            )
            if np.isfinite(value) and value <= base + 1e-4 * dot:
                break
            step *= 0.5
        else:
            raise ArithmeticError("Line search failed")
        F, U, b, offset = ft, ut, bt, ot
        aa, bb = weights(j, s, data, o)
        if reliability is not None and o.variant != "uniform":
            aa *= reliability
            aa /= aa.sum()
        drift = max(np.max(abs(aa - alpha)), np.max(abs(bb - beta)))
        alpha, beta = aa, bb
        trace.append([base, value, step, drift])
        step = min(1.3 * step, 50.0)
        if base - value <= o.tol * max(1, abs(base)) and drift <= np.sqrt(o.tol):
            break
    if o.mode == "enhanced":
        shift = np.min(U[-1], axis=0)
        U[-1] = U[-1] - shift
        b = b + k * shift
    return Model(F, U, b, alpha, beta, np.array(trace), initial, offset, reliability)


def fit(xs, weak, ox, options=Options()):
    """Fit on observed view rows and weak labels (NaN = unobserved)."""
    prepared = prepare(xs, ox, similarity=options.mode == "enhanced")
    return optimize(prepared, np.asarray(weak, float), options)
