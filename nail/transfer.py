"""Two passes of conditional label estimation around one masked kernel solve."""

import numpy as np

from .model import optimize
from .refine import assoc, conditional, feature_residual, prepare_views, refined_options
from .start import read_labels


def transfer_options(**overrides):
    """Return a full v3 configuration. Override only the fields you need."""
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


def transfer_start(prep, weak, ridge=4.0, *, nonempty=False, propagate=True):
    """Propagate label residuals through views, then correct conditional errors.

    The observed mask stays fixed. Soft values never become training labels
    in the focal loss. Setting propagate=False removes the first label pass.
    """
    y, observed, prior = read_labels(weak)
    c = y.shape[1]

    def estimate(f):
        if c <= 16:
            return conditional(weak, f, 0.1, 1.0)
        if c <= 32:
            return assoc(weak, f, 6.0, 0.25, 1.0)
        return assoc(weak, f, 4.0, 0.05, 1.0)

    start = estimate(0.0) if propagate else np.zeros_like(y)
    f, _ = feature_residual(prep, weak, ridge, imputed=start)
    scale = 1.5 if c <= 16 else 2.0
    warm = (prior + scale * f + estimate(f)).clip(1.0e-4, 1 - 1.0e-4)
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
    residual=1.0,
    width=50,
    noise=None,
):
    """Fit v3 on the supplied rows. Missing labels must be NaN.

    Set nonempty=True only for tasks where annotations require a positive
    label. This option affects partially labeled rows with no known positive.
    Call model.scores() to include the fixed logit offset.
    """
    o = transfer_options() if options is None else options
    if o.mode != "enhanced":
        raise ValueError("Use fit() for the reference constraints")
    if not all(isinstance(v, (bool, np.bool_)) for v in (nonempty, propagate, sharpen)):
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
    )
    warm = transfer_start(prep, weak, o.ridge, nonempty=nonempty, propagate=propagate)
    return optimize(
        prep, weak, o, warm, reliability=rel, residual=residual, canonical=True
    )
