"""Two passes of conditional label estimation around one masked kernel solve."""

from dataclasses import replace

import numpy as np
from scipy.special import expit, logit

from .model import label_coverage, optimize
from .refine import (
    _association,
    conditional,
    estimates,
    feature_residual,
    prepare_views,
    refined_options,
)
from .start import read_labels


def transfer_options(**overrides):
    """Use support=True for v7, balanced=True for v6 or joint=True for v5."""
    defaults = {"iterations": 2, "ridge": 4.0}
    return refined_options(**(defaults | overrides))


def _row_adjustment(warm, y, observed):
    """An optional nonempty-label assumption on partially labeled rows.

    Approximate the probability of a nonempty unknown subset by an
    independent Bernoulli model. Cap the rescaling to avoid division by zero.
    """
    rows = observed.any(1) & ~observed.all(1) & ~y.any(1)
    unknown = ~observed[rows]
    z = warm[rows]
    mass = 1.0 - np.prod(1.0 - z * unknown, axis=1, keepdims=True)
    warm[rows] = np.where(unknown, z / np.maximum(mass, 0.1), z)
    return np.minimum(warm, 1.0 - 1.0e-4)


def _log_evidence(
    terms, diagonal, ridge, soft, feature, *, coverage=1.0, support=False
):
    """Combine conditional evidence with a diagonal correction to kernel scores.

    The leverage is a regularized proxy, not an exact leave-one-out solve.
    Center the feature multipliers across the transductive sample.
    """
    y, known, prior, joint, present, count = terms
    large = len(prior) > 32
    strength = 4.0 if large else 5.0
    # co[j, i] estimates P(label i positive | label j positive).
    # The diagonal must have zero log-lift even on observed entries.
    co = (joint + strength * prior) / (present + strength)
    np.fill_diagonal(co, prior)
    # For medium label sets, compare conditional probabilities given
    # opposite target states. Both estimates use jointly observed pairs.
    reference = prior
    conditional_odds = support and not large
    if conditional_odds:
        reference = (present.T - joint + strength * prior) / (
            count - present + strength
        )
        np.fill_diagonal(reference, prior)
    positive = np.log(co / reference)
    negative = np.log1p(-co) - np.log1p(-reference)
    if conditional_odds:
        negative *= 0.75
    evidence = (y @ positive.T) / np.maximum(1, y.sum(1, keepdims=True))
    evidence += (known - y) @ negative.T

    # Remove the approximate contribution of the row's own target, including
    # its imputed entries. Completely unlabeled rows have no such target.
    leverage = (diagonal / (ridge + 0.5) * known.any(1))[:, None]
    right = (y - prior) * known + soft * (1 - known)
    corrected = feature + leverage * (feature - right)
    variance = prior * (1 - prior) + (0.01 * coverage**2 if large else 0.03)
    lift = np.clip(6.0 * corrected / np.sqrt(variance), -8.0, 8.0)
    # Limit the influence of a few large lifts on the shared column center.
    center = np.log(np.exp(lift.clip(-2.0, 2.0) if conditional_odds else lift).mean(0))
    return expit(logit(prior) + evidence + lift - (0.5 if large else 1.0) * center)


def transfer_start(
    prep,
    weak,
    ridge=4.0,
    *,
    nonempty=False,
    propagate=True,
    evidence=False,
    balanced=False,
    support=False,
):
    """Estimate missing labels without changing the observed training mask.

    The v3 additive correction remains the default. With evidence=True,
    v4 uses covariance compensation up to 16 labels and log evidence above.
    The v7 support option uses conditional odds for 17–32 labels.
    The v6 balanced option adjusts the evidence blend above 32 labels.
    """
    if not all(
        isinstance(v, (bool, np.bool_))
        for v in (nonempty, propagate, evidence, balanced, support)
    ):
        raise ValueError("Expected Boolean transfer settings")
    balanced = balanced or support
    evidence = evidence or balanced
    if weak.shape[1] <= 16:
        y, observed, prior = read_labels(weak)
        soft = conditional(weak, 0.0, 0.1, 1.0) if propagate else np.zeros_like(y)
        f, _ = feature_residual(prep, weak, ridge, imputed=soft)
        correction = conditional(weak, f, 0.1, 1.0)
        warm = prior + 1.5 * f + (1.1 if evidence else 1.0) * correction
    else:
        terms = estimates(weak)
        y, known, prior = terms[:3]
        observed = known.astype(bool)
        large = len(prior) > 32
        delta, denom = (
            _association(terms, 4.0, 0.05) if large else _association(terms, 6.0, 0.25)
        )
        residual = (y - prior) * known
        soft = (residual @ delta) / denom if propagate else np.zeros_like(y)
        f, _ = feature_residual(prep, weak, ridge, imputed=soft)
        if evidence:
            coverage = 1.0
            if balanced and large:
                rows, coverage = label_coverage(observed)
            warm = _log_evidence(
                terms,
                prep.similarity.diagonal(),
                ridge,
                soft,
                f,
                coverage=coverage,
                support=support,
            )
        if not evidence or large:
            correction = (((y - prior - f) * known) @ delta) / denom
            additive = prior + 2.0 * f + correction
            if evidence:
                # Keep a fraction of the conditional signal even where
                # the additive correction would have clipped to zero.
                lower = 0.0
                if balanced:
                    lower = 0.5 * warm + np.maximum(rows - 0.5, 0.0) * prior
                warm = 0.5 * (warm + np.clip(additive, lower, 1.0))
            else:
                warm = additive
    warm = warm.clip(1.0e-4, 1 - 1.0e-4)
    if nonempty:
        return _row_adjustment(warm, y, observed)
    return warm


def fit_transfer(
    xs,
    weak,
    ox,
    options=None,
    *,
    nonempty=False,
    propagate=True,
    sharpen=True,
    evidence=False,
    residual=1.0,
    width=50,
    noise=None,
    both_kernels=False,
):
    """Fit v3 (default), v4 (evidence=True), v5 (joint), v6 (balanced) or v7 (support).

    Pass transfer_options(support=True) to request v7.
    Mark missing labels with NaN. Pass transfer_options(balanced=True)
    to enable the v6 warm start and bounded joint update. Versions v5 through
    v7 imply evidence=True.

    Set nonempty=True only for tasks where annotations require a positive
    label. This option affects partially labeled rows with no known positive.
    Call model.scores() to include the logit offset, which can change in v7.

    With both_kernels=True, override options.kernel and return a dictionary
    keyed by "gaussian" and "linear". The models share preprocessing and
    warm scores. Each has independent factors and weights.
    """
    o = transfer_options() if options is None else options
    if o.mode != "enhanced":
        raise ValueError("Use fit() for the reference constraints")
    if not all(
        isinstance(v, (bool, np.bool_))
        for v in (nonempty, propagate, sharpen, evidence, both_kernels)
    ):
        raise ValueError("Expected Boolean transfer settings")
    weak = np.asarray(weak, float)
    prep, rel = prepare_views(
        xs,
        ox,
        weak,
        adaptive=o.variant != "uniform",
        width=width,
        noise=noise,
        sharpen=sharpen,
        _compact=True,
    )
    warm = transfer_start(
        prep,
        weak,
        o.ridge,
        nonempty=nonempty,
        propagate=propagate,
        evidence=evidence or o.joint,
        balanced=o.balanced,
        support=o.support,
    )

    def fit_one(cfg):
        return optimize(
            prep,
            weak,
            cfg,
            warm,
            reliability=rel.copy() if both_kernels else rel,
            residual=residual,
            canonical=True,
        )

    if both_kernels:
        # The joint objectives no longer need this dense matrix.
        prep.similarity = None
        return {key: fit_one(replace(o, kernel=key)) for key in ("gaussian", "linear")}
    return fit_one(o)
