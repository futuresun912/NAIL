"""Compare bounded-memory preprocessing against direct dense formulas."""

import unittest

import numpy as np

from nail.refine import (
    _alignment,
    _centered_rbf,
    _fuse,
    _observed_copy,
    _submatrix,
    assoc,
    association_map,
    estimates,
)
from nail.start import read_labels


class KernelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(98)

    def test_tiled_rbf(self):
        for dt in (np.float32, np.float64):
            for constant in (False, True):
                x = self.rng.normal(size=(139, 23)).astype(dt)
                if constant:
                    x.fill(0)
                gram = (x @ x.T).astype(float)
                d = np.diag(gram)
                dist = np.maximum(d[:, None] + d - 2 * gram, 0.0)
                np.fill_diagonal(dist, 0.0)
                kernel = np.exp(-dist / max(dist.mean(), 1e-8))
                mean = kernel.mean(0)
                kernel += (mean.mean() - mean)[:, None]
                kernel -= mean
                kernel /= max(np.diag(kernel).mean(), 1e-8)
                np.testing.assert_allclose(
                    _centered_rbf(x), kernel, rtol=1e-14, atol=1e-15
                )

    def test_tiled_submatrix(self):
        x = self.rng.normal(size=(380, 410))
        rows = self.rng.choice(len(x), 293, replace=False)
        cols = self.rng.choice(x.shape[1], 307, replace=False)
        for a in (x, np.asfortranarray(x)):
            result = _submatrix(a, rows, cols)
            np.testing.assert_array_equal(result, a[np.ix_(rows, cols)])
            self.assertFalse(np.shares_memory(result, a))

    def test_two_views_with_few_shared_rows(self):
        ox = np.zeros((351, 2), bool)
        ox[::2, 0] = True
        ox[1::2, 1] = True
        ox[::30] = True
        rows = [np.flatnonzero(col) for col in ox.T]
        rel = np.array([0.3, 0.7])
        parts = [self.rng.normal(size=(len(r), len(r))) for r in rows]
        expected = np.zeros((len(ox), len(ox)))
        for ix, weight, g in zip(rows, rel, parts):
            expected[np.ix_(ix, ix)] += weight * g
        scale = np.sqrt(ox @ rel)
        expected /= scale[:, None]
        expected /= scale
        np.testing.assert_allclose(
            _fuse(rows, parts, ox, rel), expected, rtol=1e-14, atol=1e-15
        )

    def test_alignment(self):
        a = self.rng.normal(size=(131, 12))
        k = a @ a.T
        off = k.copy()
        np.fill_diagonal(off, 0)
        for c in (5, 33):
            for active in (0, 1, 68, 131):
                with self.subTest(c=c, active=active):
                    labels = self.rng.normal(size=(len(a), c))
                    labels[self.rng.permutation(len(a))[active:]] = 0
                    t = labels @ labels.T
                    np.fill_diagonal(t, 0)
                    norm = np.linalg.norm(off) * np.linalg.norm(t)
                    expected = np.vdot(off, t) / (norm + 1e-12)
                    self.assertAlmostEqual(_alignment(k, labels), expected, places=13)

    def test_overlapping_blocks(self):
        ox = self.rng.random((199, 4)) < 0.7
        ox[~ox.any(1), 0] = True
        rel = np.array([0.4, 0.3, 0.2, 0.1])
        expected = np.zeros((len(ox), len(ox)))
        rows, parts = [], []
        for v, weight in enumerate(rel):
            ix = np.flatnonzero(ox[:, v])
            g = self.rng.normal(size=(len(ix), len(ix)))
            expected[np.ix_(ix, ix)] += weight * g
            rows.append(ix)
            parts.append(g)
        scale = np.sqrt(ox @ rel)
        expected /= scale[:, None]
        expected /= scale
        np.testing.assert_array_equal(_fuse(rows, parts, ox, rel), expected)

    def test_copy_and_cast(self):
        x = self.rng.integers(512, size=(151, 2048), dtype=np.uint32)
        ix = np.arange(149, 3, -1)
        for source in (x, np.asfortranarray(x), x.astype(np.float32)):
            source.setflags(write=False)
            a = _observed_copy(source, ix, np.float32)
            self.assertTrue(a.flags.c_contiguous and a.flags.writeable)
            self.assertFalse(np.shares_memory(a, source))
            np.testing.assert_array_equal(a, source[ix])

    def test_observed_counts_matches_dense(self):
        for n, c in [(96, 32), (96, 33), (1550, 260)]:
            weak = self.rng.choice([-1.0, 1.0, np.nan], size=(n, c))
            weak[::4] = np.nan
            weak[:, -1] = np.nan
            weak[:, 0] = np.where(np.isnan(weak[:, 0]), np.nan, 0.0)
            weak.setflags(write=False)
            y = (weak > 0).astype(float)
            m = np.isfinite(weak).astype(float)
            prior = (y.sum(0) + 0.5) / (m.sum(0) + 1.0)
            expected = y, m, prior, y.T @ y, y.T @ m, m.T @ m
            for result, ref in zip(estimates(weak), expected):
                self.assertEqual(result.dtype, np.float64)
                np.testing.assert_array_equal(result, ref)

    def test_invalid_observations(self):
        for invalid in (np.inf, -np.inf, 0.5, 2.0, -2.0):
            with self.assertRaises(ValueError):
                read_labels(np.array([[1.0, np.nan, invalid]]))
        for invalid in (np.full((2, 33), np.nan), np.ones(5), np.empty((2, 0))):
            with self.assertRaises(ValueError):
                estimates(invalid)

    def test_reused_association(self):
        weak = self.rng.choice([0.0, 1.0, np.nan], size=(97, 41))
        weak[::4] = np.nan
        y, observed, prior = read_labels(weak)
        delta, denominator = association_map(weak, 4, 0.05)
        for f in (0.0, self.rng.normal(size=weak.shape)):
            expected = assoc(weak, f, 4, 0.05, 1.0)
            result = (((y - prior - f) * observed) @ delta) / denominator
            np.testing.assert_allclose(result, expected, atol=1e-14)


if __name__ == "__main__":
    unittest.main()
