"""Two passes of conditional label estimation around one masked kernel solve."""

from dataclasses import dataclass, replace

import numpy as np
from scipy.special import expit, logit

from .model import Options, label_coverage, optimize
from .refine import (
    ViewBlocks,
    _association,
    conditional,
    estimates,
    feature_residual,
    prepare_blocks,
    prepare_views,
    refined_options,
)
from .start import read_labels


def transfer_options(**overrides):
    """Use recall=True for v10, calibrated=True for v9, or context=True for v8."""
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


def _label_evidence(terms, support, *, calibrated=False):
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
    evidence += (known - y) @ negative.T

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
    if calibrated and not large:
        logits = _adjust_mass(logits, known, prior)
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
    _consume=False,
    _with_calibrated=False,
):
    """Estimate missing labels without changing the observed training mask.

    The v3 additive correction remains the default. With evidence=True,
    v4 uses covariance compensation up to 16 labels and log evidence above.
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
        )
    ):
        raise ValueError("Expected Boolean transfer settings")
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
        label_evidence = None
        if context and not large:
            # Reuse the same likelihood ratios for imputation and for the
            # final update. The observed right-hand sides never change.
            label_evidence = _label_evidence(terms, support=True, calibrated=calibrated)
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
                calibrated=calibrated and adjust_mass,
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
):
    """Fit a transfer model with optional evidence and masked-label corrections.

    Pass transfer_options(recall=True) for the v10 recall-oriented start,
    calibrated=True for v9 or context=True for v8. Recall mode trades
    precision for recall. At 17–32 labels it requires the optional
    nonempty assumption to differ from v9.
    Mark missing labels with NaN. Pass transfer_options(balanced=True)
    to enable the v6 warm start and bounded joint update. Versions v5 through
    v10 imply evidence=True.

    Set nonempty=True only for tasks where annotations require a positive
    label. This option affects partially labeled rows with no known positive.
    Call model.scores() to include the logit offset, which can change in v7 and later.

    With both_kernels=True, override options.kernel and return a dictionary
    keyed by "gaussian" and "linear". The models share preprocessing and
    warm scores. Each has independent factors and weights.

    For recall=True, set compare_recall=True to return a dictionary
    keyed by "calibrated" and "recall" from one shared ridge solve.
    If both_kernels is also set, each value is a dictionary of kernels.
    Only the initial scores change. The observed labels in each fit are
    identical. With nonempty=True and 17–32 labels the recall start
    also conditions rows with no observed labels.

    With v8–v10 and more than 16 labels, wide views skip zero
    columns when they span at least an eighth of the observed matrix.
    Set skip_empty=False to retain the dense multiplication order.
    """
    o = transfer_options() if options is None else options
    if o.mode != "enhanced":
        raise ValueError("Use fit() for the reference constraints")
    if not all(
        isinstance(v, (bool, np.bool_))
        for v in (nonempty, propagate, sharpen, evidence, both_kernels, compare_recall)
    ):
        raise ValueError("Expected Boolean transfer settings")
    weak = np.asarray(weak, float)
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
):
    if compare_recall and not o.recall:
        raise ValueError("compare_recall requires transfer_options(recall=True)")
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
        _consume=True,
        _with_calibrated=compare_recall,
    )

    # Optimization no longer needs the fused kernel.
    prep.similarity = None

    def fit_start(cfg, initial):
        def fit_one(option):
            return optimize(
                prep,
                weak,
                option,
                initial,
                reliability=rel.copy() if both_kernels or compare_recall else rel,
                residual=residual,
                canonical=True,
            )

        if both_kernels:
            return {
                key: fit_one(replace(cfg, kernel=key)) for key in ("gaussian", "linear")
            }
        return fit_one(cfg)

    if compare_recall:
        base, current = warm
        return {
            "calibrated": fit_start(replace(o, recall=False, calibrated=True), base),
            "recall": fit_start(o, current),
        }
    return fit_start(o, warm)


@dataclass(frozen=True)
class TransferViews:
    """Reusable, label-independent features for a fixed row order and mask."""

    blocks: ViewBlocks
    labels: int
    options: Options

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
            )
        ):
            raise ValueError("Expected Boolean transfer settings")
        prep, rel = self.blocks.combine(
            weak,
            adaptive=self.options.variant != "uniform",
            sharpen=sharpen,
            _compact=True,
        )
        return _fit_prepared(
            prep,
            rel,
            weak,
            self.options,
            nonempty,
            propagate,
            evidence,
            residual,
            both_kernels,
            compare_recall,
        )


def prepare_transfer(
    xs, ox, labels, options=None, *, width=50, noise=None, skip_empty=None
):
    """Prepare features once for multiple weak label matrices.

    Rebuild after changing feature values, view mask, ordering or label count.
    No labels, fitted weights or predictions are retained. For one fit use
    fit_transfer to release the per-view kernels before optimizing.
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
    blocks = prepare_blocks(xs, ox, width=width, noise=noise, **flags)
    return TransferViews(blocks, labels, o)
