"""Decision penalties and public API checks for the opt-in precision fit."""

import unittest
from dataclasses import replace

import numpy as np
from scipy.special import expit, logit

import nail
from nail.data import split
from nail.transfer import _precision_shift


class PrecisionTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(915)
        self.x = [rng.random((68, d)) for d in (7, 9, 136)]
        self.y = (rng.random((68, 40)) < 0.28).astype(float)
        self.cfg = nail.transfer_options(precision=True)

    def trial(self, labels):
        return split((self.x, self.y[:, :labels]), 37)

    def assert_same_fit(self, a, b):
        np.testing.assert_allclose(a.scores(), b.scores(), rtol=1e-11, atol=1e-12)
        np.testing.assert_allclose(a.trace, b.trace, rtol=1e-11, atol=1e-12)

    def test_medium_gap_and_nonempty_gate(self):
        for labels in (17, 32):
            weak = np.zeros((6, labels))
            weak[:, :4] = np.nan
            weak[1, 4] = 1
            weak[2, 1:] = 0
            weak[3] = 0
            weak[5] = np.nan
            # High observed scores cannot compete with the unknown candidates.
            z = np.where(np.isnan(weak), -1.0, 20.0)
            z[:2, :4] = [0.25, 0, -0.25, -0.5]
            z[2, 0] = 0.2
            z[4, :2] = [0.75, 0.1]
            z[5, :2] = 0.4
            expected = np.zeros_like(z)
            expected[0, :3] = [0.025, 0.025, 0.0125]
            expected[5, :2] = 0.05
            weak.flags.writeable = z.flags.writeable = False
            np.testing.assert_allclose(_precision_shift(z, weak, True), expected)
            np.testing.assert_array_equal(_precision_shift(z, weak, False), 0)
            np.testing.assert_array_equal(
                _precision_shift(z[:, :16], weak[:, :16], True), 0
            )

    def test_wide_budget_matches_strict_rank_reference(self):
        weak = np.zeros((12, 33))
        weak[:6, 0] = 1
        weak[:5, 1] = 1
        weak[:3, 3:8] = 1
        weak[10:] = np.nan
        weak[11, -4:] = [1, 1, 1, 0]
        known = np.isfinite(weak)
        z = np.where(known, 20.0, -1.0)
        z[10:, :8] = [0.2, 0.8, 0.45, 0.45, 0.25, -0.25, -0.5, -0.4]
        # Compare against direct counting, including ties at the budget boundary.
        support = (weak > 0).sum(0)
        budget = max(1, int(weak.shape[1] * support.sum() / known.sum()))
        self.assertEqual(budget, 2)
        expected = np.zeros_like(z)
        for i, j in zip(*np.where(~known & (support <= 5))):
            better = np.count_nonzero(z[i, ~known[i]] > z[i, j])
            rank = 1 + better + np.count_nonzero(weak[i] > 0)
            penalty = 0.1 * np.clip(rank - budget, 0, 3)
            expected[i, j] = penalty * np.clip(1 + 2 * z[i, j], 0, 1)
        weak.flags.writeable = z.flags.writeable = False
        for nonempty in (False, True):
            delta = _precision_shift(z, weak, nonempty)
            np.testing.assert_allclose(delta, expected)
            np.testing.assert_array_equal(delta[known], 0)
            for i in (10, 11):
                rare = ~known[i] & (support <= 5)
                before = z[i, rare]
                after = before - delta[i, rare]
                np.testing.assert_array_equal(
                    before[:, None] > before, after[:, None] > after
                )

    def test_options_and_invalid_comparisons(self):
        self.assertFalse(nail.transfer_options().precision)
        for bad in ("yes", 1, None):
            with self.assertRaises(ValueError):
                nail.transfer_options(precision=bad)
        for mode in ("paper", "bias"):
            with self.assertRaises(ValueError):
                nail.Options(mode=mode, precision=True)
        t = self.trial(33)
        cache = nail.prepare_transfer(t.raw, t.ox, 33, self.cfg)
        for opts in ({"compare_recall": True}, {"compare_precision": "yes"}):
            with self.assertRaises(ValueError):
                nail.fit_transfer(t.raw, t.weak, t.ox, self.cfg, **opts)
            with self.assertRaises(ValueError):
                cache.fit(t.weak, **opts)

    def test_inactive_regimes_match_ranking(self):
        baseline = nail.transfer_options(ranking=True)
        for labels, nonempty in ((6, False), (16, True), (17, False), (32, False)):
            with self.subTest(labels=labels, nonempty=nonempty):
                t = self.trial(labels)
                args = (t.raw, t.weak, t.ox)
                rank = nail.fit_transfer(*args, baseline, nonempty=nonempty)
                direct = nail.fit_transfer(*args, self.cfg, nonempty=nonempty)
                self.assert_same_fit(direct, rank)

    def test_comparison_matches_single_fits_and_both_kernels(self):
        for labels, nonempty in ((20, True), (33, False)):
            t = self.trial(labels)
            args = (t.raw, t.weak, t.ox)
            cache = nail.prepare_transfer(t.raw, t.ox, labels, self.cfg)
            opts = {
                "nonempty": nonempty,
                "compare_precision": True,
                "both_kernels": True,
            }
            direct = nail.fit_transfer(*args, self.cfg, **opts)
            cached = cache.fit(t.weak, **opts)
            for models in (direct, cached):
                self.assertEqual(set(models), {"ranking", "precision"})
                for entry in models.values():
                    self.assertEqual(set(entry), {"linear", "gaussian"})
            for kernel in ("linear", "gaussian"):
                with self.subTest(labels=labels, kernel=kernel):
                    for name in ("ranking", "precision"):
                        cfg = nail.transfer_options(kernel=kernel, **{name: True})
                        single = nail.fit_transfer(*args, cfg, nonempty=nonempty)
                        self.assert_same_fit(direct[name][kernel], single)
                        self.assert_same_fit(cached[name][kernel], single)
                    # Isolate the score adjustment by matching the effective
                    # HSIC weight. Unlike the shift, changing mu can also
                    # change scores on observed entries.
                    k = direct["precision"][kernel].F.shape[1]
                    h = max(1, min(64, k - 1))
                    mu = self.cfg.mu * (h * h if kernel == "gaussian" else h)
                    unadjusted = nail.fit_transfer(
                        *args,
                        nail.transfer_options(kernel=kernel, ranking=True, mu=mu),
                        nonempty=nonempty,
                    )
                    np.testing.assert_array_equal(
                        unadjusted.trace, direct["precision"][kernel].trace
                    )
                    rank = unadjusted.scores()
                    penalized = direct["precision"][kernel].scores()
                    z = logit(rank)
                    shift = _precision_shift(z, t.weak, nonempty)
                    np.testing.assert_allclose(penalized, expit(z - shift), atol=1e-12)
                    np.testing.assert_array_equal(penalized[t.oy], rank[t.oy])
                    self.assertTrue(np.any(penalized < rank))

    def test_aggregate_reports_and_invalid_trace(self):
        from experiments.precision import fit, verify

        t = self.trial(36)
        record, _ = fit(t, "corel5k", 1)
        self.assertEqual(len(list(verify(t, "corel5k", 1, record))), 8)
        record["v12_linear_trace"][0, 2] = 0
        with self.assertRaises(ValueError):
            list(verify(t, "corel5k", 1, record))
        single, cost = fit(t, "corel5k", 2201)
        self.assertEqual(len(list(verify(t, "corel5k", 2201, single))), 4)
        self.assertGreater(cost["speedup"], 0)

    def test_controls_isolate_rank_and_score_effects(self):
        from experiments.precision_controls import controls, dependence

        head = np.array([[0.1, 0.2], [3.0, 0.5], [1.0, 1.0]])
        raw, cka = dependence([head, head], 1.0)
        self.assertGreater(raw, 0)
        self.assertAlmostEqual(cka, 1.0)
        self.assertEqual(dependence([head[:1], head[:1]], 1.0), (0.0, 0.0))
        for c, name in [(40, "corel5k"), (20, "pascal07")]:
            rows = controls(self.trial(c), name, 7)
            self.assertEqual(len(rows), 10)
            by_name = {r["method"]: r for r in rows if r["task"] == "hidden"}
            for left, right in (
                ("scaled_only", "precision"),
                ("ranking", "penalty_only"),
            ):
                self.assertAlmostEqual(by_name[left]["hsic"], by_name[right]["hsic"])
                self.assertAlmostEqual(by_name[left]["cka"], by_name[right]["cka"])
                self.assertLessEqual(by_name[right]["fp"], by_name[left]["fp"])

    def test_shared_initialization_once(self):
        from unittest.mock import patch

        import nail.transfer as tr

        t = self.trial(40)
        with patch.object(tr, "initialize", wraps=tr.initialize) as init:
            models = nail.fit_transfer(
                t.raw, t.weak, t.ox, self.cfg, compare_precision=True, both_kernels=True
            )
            self.assertEqual(init.call_count, 1)
        # Returned arrays must have independent ownership.
        m = models["ranking"]["gaussian"]
        for n in (models["precision"]["gaussian"], models["ranking"]["linear"]):
            for key in (
                "F",
                "b",
                "alpha",
                "beta",
                "trace",
                "initial",
                "offset",
                "reliability",
            ):
                self.assertFalse(np.shares_memory(getattr(m, key), getattr(n, key)))
            for u, v in zip(m.U, n.U):
                self.assertFalse(np.shares_memory(u, v))

    def test_mask_isolation_and_cache_reuse(self):
        t = self.trial(40)
        masked = [np.where(t.ox[:, v, None], x, np.nan) for v, x in enumerate(t.raw)]
        cache = nail.prepare_transfer(masked, t.ox, 40, self.cfg)
        fewer = t.oy.copy()
        fewer[::2] = False
        for mask in (t.oy, fewer, t.oy):
            altered = replace(t, oy=mask, y=np.where(mask, t.y, 1 - t.y))
            weak = np.where(mask, t.y, np.nan)
            models = cache.fit(2 * altered.weak - 1, compare_precision=True)
            self.assertEqual(set(models), {"ranking", "precision"})
            direct = nail.fit_transfer(t.raw, weak, t.ox, self.cfg)
            self.assert_same_fit(models["precision"], direct)
            self.assert_same_fit(cache.fit(weak), direct)
            reference = nail.fit_transfer(
                t.raw, weak, t.ox, nail.transfer_options(ranking=True)
            )
            self.assert_same_fit(models["ranking"], reference)
            np.testing.assert_array_equal(
                _precision_shift(logit(reference.scores()), weak, False)[mask], 0
            )


if __name__ == "__main__":
    unittest.main()
