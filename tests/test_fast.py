"""Compare bounded-memory preprocessing against direct dense formulas."""

import unittest

import numpy as np
from nail.refine import _alignment, _fuse, _observed_copy, assoc, association_map
from nail.start import read_labels


class KernelTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(98)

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
