"""Evidence scores, masking, view reuse and archive consistency."""

import unittest

import numpy as np
from scipy.special import expit, logit

import nail
from nail.data import split
from nail.refine import estimates, prepare_blocks, prepare_views
from nail.transfer import _log_evidence, transfer_start


class EvidenceTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(18)
        self.xs = [rng.random((64, j)) for j in (8, 141, 16, 7)]
        self.labels = rng.integers(2, size=(64, 41))

    def test_mask_invariance(self):
        for c in (1, 6, 16, 17, 32, 33, 41):
            with self.subTest(c=c):
                t = split((self.xs, self.labels[:, :c]), seed=24)
                weak = t.weak
                if c > 1:
                    weak[:, -1] = np.nan
                masked = [
                    np.where(t.ox[:, j, None], x, np.nan) for j, x in enumerate(t.raw)
                ]
                config = nail.transfer_options(seed=2, kernel="linear")
                for propagate in (False, True):
                    kw = {"evidence": True, "propagate": propagate, "nonempty": True}
                    a = nail.fit_transfer(t.raw, weak, t.ox, config, **kw)
                    b = nail.fit_transfer(masked, 2 * weak - 1, t.ox, config, **kw)
                    np.testing.assert_array_equal(a.scores(), b.scores())
                    self.assertTrue(np.isfinite(a.scores()).all())
                    self.assertTrue(np.all(a.trace[:, 1] <= a.trace[:, 0] + 1e-10))
        with self.assertRaises(ValueError):
            nail.fit_transfer(t.raw, weak, t.ox, evidence="False")

    def test_evidence_by_hand(self):
        # Constant features remove the kernel term. Given a positive for
        # label four, the first three labels had two, one and zero positives.
        weak = np.full((6, 17), np.nan)
        weak[:5, :4] = [
            [1, 1, 0, np.nan],
            [1, 1, 0, 1],
            [1, 0, 0, 1],
            [0, 1, 1, 0],
            [0, 0, 1, 0],
        ]
        prep, _ = prepare_views([np.ones((6, 5))], np.ones((6, 1)), weak)
        p = transfer_start(prep, weak, evidence=True)
        priors = np.array([3.5, 3.5, 2.5]) / 6
        co = (np.array([2, 1, 0]) + 5 * priors) / 7
        odds = np.sqrt(np.prod(co[:2] / priors[:2])) * (1 - co[2]) / (1 - priors[2])
        self.assertAlmostEqual(p[0, 3], odds / (1 + odds), places=12)
        np.testing.assert_allclose(p[-1, :3], priors)
        np.testing.assert_allclose(p[:, 4:], 0.5)

    def test_diagonal_correction(self):
        weak = np.full((5, 17), np.nan)
        weak[:3, 0] = [0, 1, 1]
        terms = estimates(weak)
        f = np.full_like(weak, 0.01)
        soft = np.full_like(weak, 0.04)
        diagonal = np.arange(1.0, 6.0)
        # A holdout row never entered the ridge solve. It must be invariant
        # to the corresponding diagonal even after column normalization.
        a = _log_evidence(terms, diagonal, 2.0, soft, f)
        diagonal[3:] = 100.0
        b = _log_evidence(terms, diagonal, 2.0, soft, f)
        np.testing.assert_array_equal(a, b)
        p = terms[2][0]
        x = f[:, 0].copy()
        h = diagonal[:3] / (diagonal[:3] + 2.5)
        x[:3] = (x[:3] - h * (weak[:3, 0] - p)) / (1 - h)
        lift = np.clip(6 * x / np.sqrt(p * (1 - p) + 0.03), -8, 8)
        np.testing.assert_allclose(
            a[:, 0], expit(logit(p) + lift - np.log(np.exp(lift).mean()))
        )

    def test_blocks_multiple_masks_and_order(self):
        t = split((self.xs, self.labels), seed=9)
        original = t.ox.copy()
        blocks = prepare_blocks(t.raw, t.ox)
        t.ox[:] = False
        for adaptive, rate in [(True, 0.2), (False, 0.5), (True, 0.5), (True, 0.2)]:
            w = split((self.xs, self.labels), seed=9, s=rate).weak
            actual, weights = blocks.combine(w, adaptive=adaptive, sharpen=True)
            ref, expected = prepare_views(t.raw, original, w, adaptive, sharpen=True)
            np.testing.assert_array_equal(actual.similarity, ref.similarity)
            np.testing.assert_array_equal(weights, expected)
            actual.similarity.fill(0)
        with self.assertRaises(ValueError):
            blocks.combine(w[:-1])

    def test_archive_audit(self):
        from experiments.evidence import evaluate, summarize, verify

        t = split((self.xs, self.labels), seed=1)
        z = evaluate(t, 1, "synthetic", nail)
        rows = verify(t, 1, "synthetic", z, replay=True)
        self.assertEqual(len(summarize(rows)), 8)
        with self.assertRaises(ValueError):
            summarize(rows + rows)
        z["start"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            verify(t, 1, "synthetic", z)
