"""Public API checks for the opt-in ranking fit and its two controls."""

import unittest
from dataclasses import replace

import numpy as np

import nail
from experiments import ranking
from nail.data import split
from nail.refine import _composed_rbf
from nail.transfer import _rare_shift


class RankingTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(914)
        self.x = [rng.random((72, d)) for d in (8, 13, 141)]
        self.x[-1][:, ::3] = 0
        self.y = (rng.random((72, 40)) < 0.32).astype(float)
        self.cfg = nail.transfer_options(ranking=True)

    def trial(self, labels):
        t = split((self.x, self.y[:, :labels]), 29)
        # Exercise the support boundary even on a small synthetic split.
        for j, count in enumerate((0, 1, 5, 6)):
            visible = np.flatnonzero(t.oy[:, j])
            t.y[visible, j] = 0
            t.y[visible[:count], j] = 1
        return t

    def assert_same_fit(self, a, b):
        np.testing.assert_allclose(a.scores(), b.scores(), rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(a.trace, b.trace, rtol=1e-11, atol=1e-12)

    def test_composed_kernel_and_degenerate_view(self):
        x = self.x[0]
        gram = x @ x.T
        d = ((x[:, None] - x[None, :]) ** 2).sum(2)
        expected = np.exp(-d / d.mean())
        expected -= expected.mean(0)
        expected -= expected.mean(1, keepdims=True)
        expected /= np.diag(expected).mean()
        given = gram.copy()
        np.testing.assert_allclose(_composed_rbf(given), expected, atol=1e-13)
        np.testing.assert_array_equal(given, gram)
        np.testing.assert_array_equal(_composed_rbf(np.zeros((4, 4))), 0)

    def test_rare_correction_has_no_observed_or_unsupported_targets(self):
        t = self.trial(40)
        weak = t.weak
        p = self.y.copy() * 0.25 + 0.25
        before = p.copy()
        target, delta = _rare_shift(weak, p)
        count = (weak > 0).sum(0)
        np.testing.assert_array_equal(target, (count > 0) & (count <= 5))
        np.testing.assert_array_equal(delta[t.oy[:, target]], 0)
        self.assertTrue(np.any(delta != 0))
        np.testing.assert_array_equal(p, before)
        for group in [count > 5, count <= 5]:
            self.assertIsNone(_rare_shift(weak[:, group], p[:, group]))

    def test_archive_validation(self):
        t = self.trial(33)
        stored = ranking.fit(t, "corel5k", 29)

        def check():
            return list(ranking.verify(t, "corel5k", 29, stored))

        self.assertEqual(len(check()), 8)
        trace = stored["linear_trace"].copy()
        for bad in (trace[:, :2], -trace, trace * np.nan):
            stored["linear_trace"] = bad
            with self.assertRaises(ArithmeticError):
                check()
        stored["linear_trace"] = trace
        stored["v11"][0, 2] = np.nan
        with self.assertRaises(ValueError):
            check()

    def test_options(self):
        self.assertFalse(nail.transfer_options().ranking)
        for bad in (1, "yes", None):
            with self.assertRaises(ValueError):
                nail.transfer_options(ranking=bad)
        for mode in ("paper", "bias"):
            with self.assertRaises(ValueError):
                nail.Options(mode=mode, ranking=True)

    def test_medium_adjustment_requires_nonempty(self):
        for labels in (6, 16, 17, 32):
            t = self.trial(labels)
            for nonempty in (False, True):
                with self.subTest(labels=labels, nonempty=nonempty):
                    args = (t.raw, t.weak, t.ox)
                    controls = nail.fit_transfer(
                        *args, self.cfg, nonempty=nonempty, compare_recall=True
                    )
                    self.assertEqual(set(controls), {"calibrated", "recall", "ranking"})
                    recall = nail.fit_transfer(
                        *args, nail.transfer_options(recall=True), nonempty=nonempty
                    )
                    direct = nail.fit_transfer(*args, self.cfg, nonempty=nonempty)
                    self.assert_same_fit(controls["ranking"], direct)
                    if labels > 16 and nonempty:
                        self.assertFalse(np.array_equal(direct.initial, recall.initial))
                    else:
                        self.assert_same_fit(direct, recall)
                    self.assert_same_fit(controls["recall"], recall)

    def test_wide_comparison_matches_separate_fits(self):
        t = self.trial(33)
        cache = nail.prepare_transfer(t.raw, t.ox, 33, self.cfg)
        opts = {"nonempty": False, "compare_recall": True, "both_kernels": True}
        grouped = cache.fit(t.weak, **opts)
        direct = nail.fit_transfer(t.raw, t.weak, t.ox, self.cfg, **opts)
        for models in (grouped, direct):
            self.assertEqual(set(models), {"calibrated", "recall", "ranking"})
            for entry in models.values():
                self.assertEqual(set(entry), {"linear", "gaussian"})
        for name in grouped:
            for kernel in grouped[name]:
                with self.subTest(version=name, kernel=kernel):
                    cfg = nail.transfer_options(kernel=kernel, **{name: True})
                    alone = nail.fit_transfer(t.raw, t.weak, t.ox, cfg, nonempty=False)
                    self.assert_same_fit(grouped[name][kernel], alone)
                    self.assert_same_fit(direct[name][kernel], alone)
        rank = grouped["ranking"]["gaussian"]
        recall = grouped["recall"]["gaussian"]
        support = (t.weak > 0).sum(0)
        rare = (support >= 1) & (support <= 5)
        current, previous = rank.scores(), recall.scores()
        for mask in (t.hidden, t.holdout):
            target = mask & rare
            self.assertFalse(np.allclose(current[target], previous[target]))
        self.assertFalse(np.shares_memory(rank.F, recall.F))
        self.assertFalse(np.shares_memory(rank.offset, recall.offset))

    def test_hidden_values_and_repeated_masks(self):
        t = self.trial(40)
        masked = [np.where(t.ox[:, v, None], x, np.nan) for v, x in enumerate(t.raw)]
        cache = nail.prepare_transfer(masked, t.ox, 40, self.cfg)
        fewer = t.oy.copy()
        fewer[::2] = False
        # Cross the rare-label boundary and return to the original mask.
        fewer[:, 3] &= t.y[:, 3] == 0
        for mask in (t.oy, fewer, t.oy):
            hidden = replace(t, oy=mask, y=np.where(mask, t.y, 1 - t.y))
            weak = np.where(mask, t.y, np.nan)
            fitted = cache.fit(2 * hidden.weak - 1, nonempty=False)
            expected = nail.fit_transfer(t.raw, weak, t.ox, self.cfg)
            self.assert_same_fit(fitted, expected)
            p = fitted.scores()
            self.assertTrue(np.all((p >= 0) & (p <= 1)))
            self.assertTrue((fitted.trace[:, 1] <= fitted.trace[:, 0] + 1e-10).all())


if __name__ == "__main__":
    unittest.main()
