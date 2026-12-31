"""Samplewise AP, RS and AUC on mixed rows. HS uses all scored entries."""

import numpy as np


def metrics(y, p, mask):
    y, p, mask = np.asarray(y), np.asarray(p), np.asarray(mask, dtype=bool)
    if y.shape != p.shape or y.shape != mask.shape or not np.isfinite(p[mask]).all():
        raise ValueError("Invalid scores or mask")
    target = (y > 0) & mask
    # Threshold fixed before any evaluation. Include all-negative rows for HS.
    hs = np.mean((p[mask] > 0.5) == target[mask]) if mask.any() else np.nan
    pos = target.sum(axis=1)
    size = mask.sum(axis=1)
    use = (pos > 0) & (pos < size)
    if not use.any():
        return {
            "hs": hs,
            "ap": np.nan,
            "rs": np.nan,
            "auc": np.nan,
            "entries": int(mask.sum()),
            "mixed": 0,
        }
    scores = np.where(mask[use], p[use], -np.inf)
    order = np.argsort(-scores, axis=1, kind="stable")
    sorted_p = np.take_along_axis(scores, order, axis=1)
    hits = np.take_along_axis(target[use], order, axis=1)
    cumulative = hits.cumsum(axis=1)
    idx = np.arange(1, p.shape[1] + 1)
    # Equal scores form a group. AP uses precision at end of group.
    ends = np.ones(hits.shape, bool)
    ends[:, :-1] = sorted_p[:, 1:] != sorted_p[:, :-1]
    end = (
        np.minimum.accumulate(np.where(ends, idx, p.shape[1])[:, ::-1], axis=1)[:, ::-1]
        - 1
    )
    begin = np.maximum.accumulate(np.where(ends, idx, 0), axis=1)
    begin = np.column_stack((np.zeros(len(begin), int), begin[:, :-1]))
    tp = np.take_along_axis(cumulative, end, axis=1)
    bad = end + 1 - tp
    better = begin - np.take_along_axis(cumulative - hits, begin, axis=1)
    pairs = pos[use] * (size[use] - pos[use])
    ap = ((tp / (end + 1) * hits).sum(axis=1) / pos[use]).mean()
    rs = 1 - ((bad * hits).sum(axis=1) / pairs).mean()
    auc = 1 - (((bad + better) * hits).sum(axis=1) / (2 * pairs)).mean()
    return {
        "hs": hs,
        "ap": ap,
        "rs": rs,
        "auc": auc,
        "entries": int(mask.sum()),
        "mixed": int(use.sum()),
    }
