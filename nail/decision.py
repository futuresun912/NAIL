"""Optional operating point for transductive, randomly missing labels."""

import numpy as np

from .start import read_labels


def observed_density_cutoff(scores, weak, targets):
    """Estimate a global positive budget solely from the observed training entries.

    Using the scores of *unlabelled* candidates is transductive. All tied
    candidates get the same decision. The fixed 0.5 results remain primary.
    """
    y, obs, _ = read_labels(weak)
    targets = np.asarray(targets, bool)
    scores = np.asarray(scores, float)
    if (
        scores.shape != y.shape
        or targets.shape != y.shape
        or (obs & targets).any()
        or not targets.any()
    ):
        raise ValueError("Select a non-empty subset of unobserved entries")
    z = scores[targets]
    if not np.isfinite(z).all():
        raise ValueError("Nonfinite candidate scores")
    k = int(np.floor(len(z) * (y.sum() / obs.sum()) + 0.5))
    if k == 0:
        return float(z.max())
    if k == len(z):
        return float(np.nextafter(z.min(), -np.inf))
    return float(np.partition(z, len(z) - k - 1)[len(z) - k - 1])
