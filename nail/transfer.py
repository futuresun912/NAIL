"""Two passes of conditional label estimation around one masked kernel solve."""

from copy import deepcopy
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import expit, logit

from .model import Options, initialize, label_coverage, latent_dimension, optimize
from .refine import (
    ViewBlocks,
    _association,
    _composed_rbf,
    conditional,
    estimates,
    feature_residual,
    prepare_blocks,
    prepare_views,
    refined_options,
)
from .start import read_labels


def transfer_options(**overrides):
    """Use cardinality=True for v13, precision=True for v12 or ranking=True for v11."""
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


def _label_evidence(terms, support, *, calibrated=False, separate=False):
    """Log likelihood contributions from visible positive and negative labels."""
    y, known, prior, joint, present, count = terms
    large = len(prior) > 32
    strength = 4.0 if large else (1.0 if calibrated else 5.0)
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
    observed_negative = (known - y) @ negative.T
    evidence += observed_negative
    if separate:
        # Undo the medium-label 0.75 weight for the final correction.
        return evidence, observed_negative / 0.75
    return evidence


def _adjust_mass(logits, known, prior):
    """Shrink predicted positive counts toward the prior on missing entries.

    One shared shift preserves within-row ranking. Flooring both counts
    makes the correction zero on fully observed rows.
    """
    missing = 1.0 - known
    expected = np.maximum((missing * prior).sum(1, keepdims=True), 0.2)
    predicted = np.maximum((missing * expit(logits)).sum(1, keepdims=True), 0.2)
    return logits - 0.5 * np.log(predicted / expected)


def _log_evidence(
    terms,
    diagonal,
    ridge,
    soft,
    feature,
    *,
    coverage=1.0,
    support=False,
    label_evidence=None,
    negative_term=None,
    calibrated=False,
):
    """Combine conditional evidence with a diagonal correction to kernel scores.

    The leverage is a regularized proxy, not an exact leave-one-out solve.
    Center the feature multipliers across the transductive sample.
    """
    y, known, prior = terms[:3]
    large = len(prior) > 32
    conditional_odds = support and not large
    evidence = (
        _label_evidence(terms, support, calibrated=calibrated)
        if label_evidence is None
        else label_evidence
    )

    # Remove the approximate contribution of the row's own target, including
    # its imputed entries. Completely unlabeled rows have no such target.
    leverage = (diagonal / (ridge + 0.5) * known.any(1))[:, None]
    right = (y - prior) * known + soft * (1 - known)
    corrected = feature + leverage * (feature - right)
    variance = prior * (1 - prior) + (0.01 * coverage**2 if large else 0.03)
    lift = np.clip(6.0 * corrected / np.sqrt(variance), -8.0, 8.0)
    # Limit the influence of a few large lifts on the shared column center.
    center = np.log(np.exp(lift.clip(-2.0, 2.0) if conditional_odds else lift).mean(0))
    logits = logit(prior) + evidence + lift - (0.5 if large else 1.0) * center
    if negative_term is not None:
        # Leave the propagated targets unchanged. For nonempty tasks a
        # visible positive already satisfies the annotation constraint.
        # Use less negative evidence on those rows and temper low priors.
        have = y.any(1, keepdims=True)
        ranked = logits + (0.5 - have) * negative_term
        if calibrated:
            ranked = _adjust_mass(ranked, known, prior)
        ranked += have * (prior - prior.max())
    if calibrated and not large:
        logits = _adjust_mass(logits, known, prior)
    if negative_term is not None:
        return expit(logits), expit(ranked)
    return expit(logits)


def _single_positive(warm, y, observed):
    """Mix nonempty conditioning with a sharpened single-positive hypothesis.

    Only missing positions compete for the single positive. The odds are
    computed before conditioning, with probabilities already clipped.
    """
    rows = ~y.any(1) & ~observed.all(1)
    missing = ~observed[rows]
    p = warm[rows]
    odds = np.where(missing, (p / (1.0 - p)) ** 1.5, 0.0)
    single = odds / odds.sum(1, keepdims=True)
    adjusted = _row_adjustment(warm, y, observed)
    mixed = 0.5 * (adjusted[rows] + single)
    adjusted[rows] = np.where(missing, np.minimum(mixed, 1.0 - 1e-4), p)
    return adjusted


def _support_boost(warm, y):
    """Shrink the complement of a plausible positive, most for low support.

    The exponent approaches one for low scores. Columns without any
    positive observations have no evidence for a boost.
    """
    support = y.sum(0)
    strength = np.where(support > 0, 0.5 + 7.5 / (support + 5.0), 0.0)
    # Work by tiles to keep transient arrays small on large label sets.
    for i in range(0, len(warm), 128):
        block = warm[i : i + 128]
        power = 1.0 + strength * np.minimum(1.0, 5.0 * block)
        np.power(1.0 - block, power, out=block, where=strength > 0)
        np.subtract(1.0, block, out=block, where=strength > 0)
    np.minimum(warm, 1.0 - 1e-4, out=warm)
    return warm


def _rare_shift(weak, calibrated):
    """Estimate a logit correction for unseen entries with 1–5 positives.

    Source features use observed common labels and calibrated imputations.
    Multiply in feature space to avoid an n-by-n row similarity matrix.
    """
    support = (weak > 0).sum(0)
    target = (support > 0) & (support <= 5)
    source = support > 5
    if not target.any() or not source.any():
        return None
    z = calibrated[:, source]
    p = z.mean(0)
    visible = weak[:, source]
    np.copyto(z, visible > 0, where=~np.isnan(visible))
    z -= z.mean(0)
    z /= np.sqrt(p * (1.0 - p) + 0.01)
    np.clip(z, -3.0, 4.0, out=z)
    z /= 0.1 + np.linalg.norm(z, axis=1, keepdims=True)
    labels = weak[:, target]
    delta = z @ (z.T @ (labels > 0))
    delta *= 0.25 / np.sqrt(1.0 + support[target])
    delta[~np.isnan(labels)] = 0.0
    return target, delta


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
    context=False,
    calibrated=False,
    adjust_mass=True,
    recall=False,
    ranking=False,
    _consume=False,
    _with_calibrated=False,
):
    """Estimate missing labels without changing the observed training mask.

    The v3 additive correction remains the default. With evidence=True,
    v4 uses covariance compensation up to 16 labels and log evidence above.
    With ranking=True the nonempty medium-label start uses row-dependent
    evidence. For the full v11 pipeline including the composed view kernels
    and rare-label correction above 32 labels, use fit_transfer.
    With recall=True, v10 boosts supported labels above 32 labels. At
    17–32 labels it mixes in a single-positive hypothesis if nonempty=True.
    In v9, calibrated adjusts the final row mass at 17–32 labels and
    uses a fixed blend for fully unlabeled rows above 32 labels.
    Use adjust_mass=False to isolate the v9 conditional smoothing control.
    The v8 context option transfers bounded conditional probabilities
    at 17–32 labels and gates the additive correction for larger sets.
    The v7 support option uses conditional odds for 17–32 labels.
    The v6 balanced option adjusts the evidence blend above 32 labels.
    """
    if not all(
        isinstance(v, (bool, np.bool_))
        for v in (
            nonempty,
            propagate,
            evidence,
            balanced,
            support,
            context,
            calibrated,
            adjust_mass,
            recall,
            ranking,
        )
    ):
        raise ValueError("Expected Boolean transfer settings")
    recall = recall or ranking
    rank_medium = ranking and nonempty and 16 < weak.shape[1] <= 32
    calibrated = calibrated or recall
    context = context or calibrated
    support = support or context
    balanced = balanced or support
    evidence = evidence or balanced
    if weak.shape[1] <= 16:
        y, observed, prior = read_labels(weak)
        soft = conditional(weak, 0.0, 0.1, 1.0) if propagate else np.zeros_like(y)
        f, _ = feature_residual(prep, weak, ridge, imputed=soft, _consume=_consume)
        correction = conditional(weak, f, 0.1, 1.0)
        warm = prior + 1.5 * f + (1.1 if evidence else 1.0) * correction
    else:
        terms = estimates(weak)
        y, known, prior = terms[:3]
        observed = known.astype(bool)
        large = len(prior) > 32
        label_evidence = negative_term = None
        if context and not large:
            # Reuse the same likelihood ratios for imputation and for the
            # final update. The observed right-hand sides never change.
            label_evidence = _label_evidence(
                terms, support=True, calibrated=calibrated, separate=rank_medium
            )
            if rank_medium:
                label_evidence, negative_term = label_evidence
            if propagate:
                post = expit(logit(prior) + label_evidence).clip(1e-4, 1 - 1e-4)
                if nonempty:
                    post = _row_adjustment(post, y, observed)
                soft = np.clip(post - prior, -0.2, 0.2)
            else:
                soft = np.zeros_like(y)
        else:
            delta, denom = (
                _association(terms, 4.0, 0.05)
                if large
                else _association(terms, 6.0, 0.25)
            )
            residual = (y - prior) * known
            soft = (residual @ delta) / denom if propagate else np.zeros_like(y)
        f, _ = feature_residual(prep, weak, ridge, imputed=soft, _consume=_consume)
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
                label_evidence=label_evidence,
                negative_term=negative_term,
                calibrated=calibrated and adjust_mass,
            )
            if rank_medium:
                warm, ranked = warm
                ranked = _single_positive(ranked.clip(1e-4, 1 - 1e-4), y, observed)
                if not _with_calibrated:
                    return ranked
        if not evidence or large:
            correction = (((y - prior - f) * known) @ delta) / denom
            additive = prior + 2.0 * f + correction
            if evidence:
                # Keep a fraction of the conditional signal even where
                # the additive correction would have clipped to zero.
                lower = 0.0
                if balanced:
                    lower = 0.5 * warm + np.maximum(rows - 0.5, 0.0) * prior
                additive = np.clip(additive, lower, 1.0)
                if context:
                    # Near zero, a small absolute error in the additive term
                    # can dominate the ordering of rare labels.
                    blend = np.minimum(0.5, warm + additive)
                    if calibrated:
                        # Without visible labels there is no within-row
                        # evidence to justify confidence-dependent mixing.
                        blend[rows[:, 0] == 0] = 0.25
                    warm = warm + blend * (additive - warm)
                else:
                    warm = 0.5 * (warm + additive)
            else:
                warm = additive
    warm = warm.clip(1.0e-4, 1 - 1.0e-4)
    if _with_calibrated:
        # The two fits share all conditional evidence and one ridge solve.
        # Separate buffers even when the starts coincide.
        base = warm.copy()
        if nonempty:
            base = _row_adjustment(base, y, observed)
    if recall and len(prior) > 32:
        warm = _support_boost(warm, y)
    if nonempty:
        if recall and 16 < len(prior) <= 32:
            warm = _single_positive(warm, y, observed)
        else:
            warm = _row_adjustment(warm, y, observed)
    if _with_calibrated and rank_medium:
        return base, warm, ranked
    return (base, warm) if _with_calibrated else warm


def histogram_options(weak, context, calibrated=False):
    """Preprocessing flags shared by fitting and the matched controls."""
    labels = weak.shape[1] if weak.ndim == 2 else 0
    return _view_flags(labels, context, calibrated)


def _view_flags(labels, context, calibrated):
    return {
        "fourth_root": (context or calibrated)
        and labels > 16
        and (calibrated or labels <= 32),
        "skip_empty": (context or calibrated) and labels > 16,
    }


def _precision_shift(logits, weak, nonempty):
    """Positive logit penalties based exclusively on unknown-score ranks and observations.

    Above 32 labels the estimated row cardinality is a soft budget. Only
    rare columns can be penalized and ties receive identical rank. For
    nonempty medium tasks a small top-two gap signals ambiguity. The
    linear gate leaves low scores alone and is monotone after subtraction.
    """
    n, c = weak.shape
    penalty = np.zeros_like(logits)
    if c <= 16 or (c <= 32 and not nonempty):
        return penalty
    known = ~np.isnan(weak)
    positive = weak > 0
    seen = positive.sum(1)
    candidates = np.where(known, -np.inf, logits)
    if c <= 32:
        rows = (seen == 0) & (known.sum(1) <= c - 2)
        best = np.partition(candidates[rows], -2, axis=1)[:, -2:]
        gap = best[:, 1] - best[:, 0]
        penalty[rows] = (
            0.1
            * np.maximum(0.5 - gap, 0)[:, None]
            * np.clip(1.0 + 2.0 * logits[rows], 0.0, 1.0)
        )
    else:
        rare = positive.sum(0) <= 5
        if not rare.any():
            return penalty
        budget = max(1, c * int(seen.sum()) // int(known.sum()))
        k = min(c, budget + 2)
        # Only three boundary comparisons are needed for a capped penalty.
        candidates.partition(-k, axis=1)
        top = candidates[:, -k:]
        top.sort(axis=1)
        z = logits[:, rare]
        count = np.zeros(z.shape, dtype=np.uint8)
        for j in range(budget, budget + 3):
            rank = j - seen
            threshold = top[np.arange(n), -np.clip(rank, 1, k)]
            threshold[rank <= 0] = np.inf
            threshold[rank > k] = -np.inf
            count += z < threshold[:, None]
        penalty[:, rare] = 0.1 * count * np.clip(1.0 + 2.0 * z, 0.0, 1.0)
    penalty[known] = 0.0
    return penalty


def _cardinality_shift(logits, weak, nonempty):
    """Refine unknown logits after the precision correction.

    For wide label spaces compare the candidate's rank with a soft estimate
    of the total positives per row. All boundaries are computed before any
    shift. At medium dimensions, use conditional label relationships on the
    residuals of the unknown predictions instead of competing with known
    positives. The fit and the mask remain unchanged in both cases.
    """
    n, c = weak.shape
    if c <= 16 or (c <= 32 and not nonempty):
        return np.zeros_like(logits)
    known = ~np.isnan(weak)
    if c <= 32:
        terms = estimates(weak)
        effects, _ = _association(terms, 5.0, 0.0)
        residual = expit(2.7 * logits) - terms[2]
        residual[known] = 0.0
        delta = (0.2 * (residual @ effects)) * np.clip(1.0 + 2.0 * logits, 0, 1)
    else:
        positive = weak > 0
        support = positive.sum(0)
        budget = max(1, c * int(support.sum()) // int(known.sum()))
        slots = budget - positive.sum(1)
        # Only the last slot and the first extra slot are needed. Partition
        # a single working copy, never an n-by-c-by-c comparison tensor.
        width = min(c, budget + 1)
        scores = np.where(known, -np.inf, logits)
        scores.partition(-width, axis=1)
        scores[:, -width:].sort(axis=1)

        def boundary(rank):
            threshold = scores[np.arange(n), -np.clip(rank, 1, width)]
            threshold[rank <= 0] = np.inf
            threshold[rank > width] = -np.inf
            return threshold[:, None]

        boost = np.where((support > 0) & (support <= 5), 0.25, 0.10)
        delta = np.where(logits >= boundary(slots), boost, 0.0)
        delta[logits < boundary(slots + 1)] = -0.50
    delta[known] = 0.0
    return delta


def cardinality_scores(precision_scores, weak, *, nonempty=False):
    """Update a full v12 score matrix to v13 without features or a new fit.

    Use the same weak labels, row order, columns and nonempty setting as
    the precision=True model. Do not pass thresholded or already corrected
    predictions. Use full precision, since rounded ties may change ranks.
    This returns scores only. It does not modify the source estimator.
    """
    if not isinstance(nonempty, (bool, np.bool_)):
        raise TypeError("Expected a Boolean nonempty setting")
    weak = np.asarray(weak, float)
    _, known, _ = read_labels(weak)
    scores = np.asarray(precision_scores, float)
    if scores.shape != weak.shape or not np.all((scores > 0) & (scores < 1)):
        raise ValueError("Expected aligned v12 scores strictly between zero and one")
    c = weak.shape[1]
    if c <= 16 or (c <= 32 and not nonempty):
        return scores.copy()
    z = logit(scores)
    change = _cardinality_shift(z, weak, nonempty)
    # Preserve all unadjusted values exactly, even at a decision boundary.
    result = scores.copy()
    np.copyto(result, expit(z + change), where=(change != 0) & ~known)
    return result


def _precision_options(o, k):
    """Partially or fully offset HSIC's rank normalization for v12.

    Gaussian kernel entries are bounded. Keep one power of (k-1) in
    the denominator for unbounded linear kernels. Cap extrapolation to
    high ranks. The multiplier stays fixed throughout the line search.
    """
    h = max(1, min(64, k - 1))
    return replace(o, mu=o.mu * (h * h if o.kernel == "gaussian" else h))


def _check_comparison(o, compare_recall, compare_precision):
    if o.cardinality and (compare_recall or compare_precision):
        raise ValueError("Use separate fits for cardinality comparisons")
    if o.precision and compare_recall:
        raise ValueError("For precision=True use compare_precision, not compare_recall")
    if compare_precision and not o.precision:
        raise ValueError("compare_precision requires precision=True")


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
    skip_empty=None,
    compare_recall=False,
    compare_precision=False,
):
    """Fit a transfer model with optional evidence and masked-label corrections.

    Pass transfer_options(cardinality=True) for v13. This adds a rank
    adjustment above 32 labels and transfers conditional evidence between
    missing labels at 17–32 labels with nonempty=True. It inherits v12's
    HSIC scaling. Use model.scores() to include all corrections. The
    comparison flags are reserved for earlier versions.

    Pass transfer_options(precision=True) for v12. This extends v11 with
    a rank-dependent HSIC weight and conservative logit penalties. It
    applies above 32 labels and at 17–32 labels with nonempty=True.
    Set compare_precision=True for a dict keyed by "ranking" (v11) and
    "precision" (v12), optionally with both_kernels=True. They reuse
    the same feature blocks, ridge fit, warm scores and initial factors.
    Keep compare_recall=False for this comparison.

    Pass transfer_options(ranking=True) for v11. At 17–32 labels with
    nonempty=True it adjusts the final conditional evidence. Above 32 labels
    it composes the view RBF with another RBF and updates model.offset on
    missing entries of supported rare labels after optimization. Always
    call model.scores() to include the offset. At 16 labels or fewer v11
    agrees with v10.
    Pass transfer_options(recall=True) for the v10 recall-oriented start,
    calibrated=True for v9 or context=True for v8. Recall mode trades
    precision for recall. At 17–32 labels it requires the optional
    nonempty assumption to differ from v9.
    Mark missing labels with NaN. Pass transfer_options(balanced=True)
    to enable the v6 warm start and bounded joint update. Versions v5 through
    v13 imply evidence=True.

    Set nonempty=True only for tasks where annotations require a positive
    label. In ranking mode it also gates the medium-label adjustment.
    Call model.scores() to include the logit offset, which can change in v7 and later.

    With both_kernels=True, override options.kernel and return a dictionary
    keyed by "gaussian" and "linear". The models share preprocessing and
    warm scores. Each has independent factors and weights.

    For recall=True, set compare_recall=True to return a dictionary
    keyed by "calibrated" and "recall" from one shared ridge solve.
    With ranking=True, compare_recall=True also returns "ranking".
    Above 32 labels it reuses the same view products and projections,
    with a separate ridge solve for the composed kernels. Otherwise the
    three versions share one solve. With both_kernels each version
    contains a dictionary of kernels.
    Every version sees the same observed labels. With nonempty=True
    and 17–32 labels the recall start also conditions rows with no
    observed labels.

    With v8–v13 and more than 16 labels, wide views skip zero
    columns when they span at least an eighth of the observed matrix.
    Set skip_empty=False to retain the dense multiplication order.
    """
    o = transfer_options() if options is None else options
    if o.mode != "enhanced":
        raise ValueError("Use fit() for the reference constraints")
    if not all(
        isinstance(v, (bool, np.bool_))
        for v in (
            nonempty,
            propagate,
            sharpen,
            evidence,
            both_kernels,
            compare_recall,
            compare_precision,
        )
    ):
        raise ValueError("Expected Boolean transfer settings")
    weak = np.asarray(weak, float)
    _check_comparison(o, compare_recall, compare_precision)
    compose = o.uses_ranking and weak.ndim == 2 and weak.shape[1] > 32
    if compose and compare_recall:
        views = prepare_transfer(
            xs, ox, weak.shape[1], o, width=width, noise=noise, skip_empty=skip_empty
        )
        return views.fit(
            weak,
            nonempty=nonempty,
            propagate=propagate,
            sharpen=sharpen,
            evidence=evidence,
            residual=residual,
            both_kernels=both_kernels,
            compare_recall=compare_recall,
        )
    flags = histogram_options(weak, o.context, o.uses_calibration)
    if skip_empty is not None:
        flags["skip_empty"] = skip_empty
    prep, rel = prepare_views(
        xs,
        ox,
        weak,
        adaptive=o.variant != "uniform",
        width=width,
        noise=noise,
        sharpen=sharpen,
        _compact=True,
        _compose=compose,
        _fast=o.cardinality and weak.ndim == 2 and weak.shape[1] > 16,
        **flags,
    )
    return _fit_prepared(
        prep,
        rel,
        weak,
        o,
        nonempty,
        propagate,
        evidence,
        residual,
        both_kernels,
        compare_recall,
        compare_precision,
    )


def _fit_prepared(
    prep,
    rel,
    weak,
    o,
    nonempty,
    propagate,
    evidence,
    residual,
    both_kernels,
    compare_recall,
    compare_precision,
):
    if compare_recall and not o.uses_recall:
        raise ValueError("compare_recall requires recall=True or ranking=True")
    rank_large = o.uses_ranking and weak.shape[1] > 32
    warm = transfer_start(
        prep,
        weak,
        o.ridge,
        nonempty=nonempty,
        propagate=propagate,
        evidence=evidence or o.joint,
        balanced=o.balanced,
        support=o.support,
        context=o.context,
        calibrated=o.calibrated,
        recall=o.recall,
        ranking=o.uses_ranking,
        _consume=True,
        _with_calibrated=compare_recall or rank_large,
    )

    # Optimization no longer needs the fused kernel.
    prep.similarity = None

    shift = None
    if rank_large:
        base, warm = warm
        shift = _rare_shift(weak, base)
        del base

    shared = None
    if o.uses_precision and (compare_precision or both_kernels):
        shared = initialize(prep, weak, o, warm, canonical=True)
    precision_active = rank_large or (weak.shape[1] > 16 and nonempty)

    def fit_start(cfg, initial):
        def fit_one(option):
            adjust = option.uses_precision and precision_active
            if adjust:
                k = latent_dimension(prep, weak.shape[1], option.ratio)
                option = _precision_options(option, k)
            model = optimize(
                prep,
                weak,
                option,
                initial,
                reliability=rel.copy()
                if both_kernels or compare_recall or compare_precision
                else rel,
                residual=residual,
                canonical=True,
                _initial_factors=shared,
            )
            if shift is not None:
                target, delta = shift
                if model.offset is None:
                    model.offset = np.zeros_like(initial)
                model.offset[:, target] += delta
            if adjust:
                logits = model.F @ model.U[-1] + model.b
                if model.offset is None:
                    model.offset = np.zeros_like(initial)
                logits += model.offset
                penalty = _precision_shift(logits, weak, nonempty)
                model.offset -= penalty
                if option.cardinality:
                    logits -= penalty
                    model.offset += _cardinality_shift(logits, weak, nonempty)
            return model

        if both_kernels:
            return {
                key: fit_one(replace(cfg, kernel=key)) for key in ("gaussian", "linear")
            }
        return fit_one(cfg)

    if compare_precision:
        baseline = fit_start(replace(o, precision=False, ranking=True), warm)
        current = fit_start(o, warm) if precision_active else deepcopy(baseline)
        return {"ranking": baseline, "precision": current}
    if compare_recall:
        base, current, *ranked = warm
        if o.ranking and not ranked:
            # Small label sets, or medium sets without nonempty conditioning,
            # have identical starts for v9, v10 and v11. Keep mutable state
            # independent even when a single optimization suffices.
            result = fit_start(o, current)
            return {
                "calibrated": deepcopy(result),
                "recall": deepcopy(result),
                "ranking": result,
            }
        models = {
            "calibrated": fit_start(
                replace(o, ranking=False, recall=False, calibrated=True), base
            ),
            "recall": fit_start(replace(o, ranking=False, recall=True), current),
        }
        if ranked:
            models["ranking"] = fit_start(o, ranked[0])
        return models
    return fit_start(o, warm)


@dataclass(frozen=True)
class TransferViews:
    """Reusable, label-independent features for a fixed row order and mask."""

    blocks: ViewBlocks
    labels: int
    options: Options
    composed: ViewBlocks | None = None

    def fit(
        self,
        weak,
        *,
        nonempty=False,
        propagate=True,
        sharpen=True,
        evidence=False,
        residual=1.0,
        both_kernels=False,
        compare_recall=False,
        compare_precision=False,
    ):
        """Recompute weights, ridge fit and optimization for a new label mask."""
        weak = np.asarray(weak, float)
        if weak.shape != (len(self.blocks.ox), self.labels):
            raise ValueError("Labels must match the prepared rows and label count")
        if not all(
            isinstance(v, (bool, np.bool_))
            for v in (
                nonempty,
                propagate,
                sharpen,
                evidence,
                both_kernels,
                compare_recall,
                compare_precision,
            )
        ):
            raise ValueError("Expected Boolean transfer settings")
        _check_comparison(self.options, compare_recall, compare_precision)
        controls = None
        if self.composed is not None and compare_recall:
            # v9/v10 need the unmodified view kernels, even in a joint run.
            original = replace(self.options, ranking=False, recall=True)
            controls = TransferViews(self.blocks, self.labels, original).fit(
                weak,
                nonempty=nonempty,
                propagate=propagate,
                sharpen=sharpen,
                evidence=evidence,
                residual=residual,
                both_kernels=both_kernels,
                compare_recall=True,
            )
        blocks = self.blocks if self.composed is None else self.composed
        prep, rel = blocks.combine(
            weak,
            adaptive=self.options.variant != "uniform",
            sharpen=sharpen,
            _compact=True,
            _upper=self.options.cardinality and self.labels > 16,
        )
        result = _fit_prepared(
            prep,
            rel,
            weak,
            self.options,
            nonempty,
            propagate,
            evidence,
            residual,
            both_kernels,
            compare_recall and controls is None,
            compare_precision,
        )
        if controls is not None:
            return {**controls, "ranking": result}
        return result


def prepare_transfer(
    xs, ox, labels, options=None, *, width=50, noise=None, skip_empty=None
):
    """Prepare features once for multiple weak label matrices.

    Ranking mode above 32 labels retains both view kernel sets, so the
    same cache can also produce v9 and v10. For a single ranking fit use
    fit_transfer to discard original view kernels as each is transformed.
    Rebuild after changing feature values, view mask, ordering or label count.
    No labels, fitted weights or predictions are retained.
    """
    if (
        isinstance(labels, (bool, np.bool_))
        or not isinstance(labels, (int, np.integer))
        or labels < 1
    ):
        raise ValueError("Expected a positive label count")
    o = transfer_options() if options is None else options
    if o.mode != "enhanced":
        raise ValueError("Use fit() for the reference constraints")
    flags = _view_flags(labels, o.context, o.uses_calibration)
    if skip_empty is not None:
        flags["skip_empty"] = skip_empty
    # A v11/v12 comparison uses only composed blocks above 32 labels.
    blocks = prepare_blocks(
        xs,
        ox,
        width=width,
        noise=noise,
        _compose=o.uses_precision and labels > 32,
        _fast=o.cardinality and labels > 16,
        **flags,
    )
    composed = None
    if o.ranking and not o.uses_precision and labels > 32:
        composed = replace(blocks, parts=[_composed_rbf(k) for k in blocks.parts])
    return TransferViews(blocks, labels, o, composed)
