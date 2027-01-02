"""Tests for the opt-in v10 transfer start and the paired experiment."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

import nail
from experiments.evidence import defaults, evaluate, verify
from experiments.recall_diagnostics import matched_cutoff
from experiments.recall_reuse import independent_mask
from nail import transfer as tr
from nail.data import split


class RecallTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(912)
        self.x = [rng.random((75, d)) for d in (8, 9, 7, 139)]
        self.y = (rng.random((75, 41)) < 0.21).astype(float)
        self.cfg = nail.transfer_options(recall=True)

    def test_single_positive_excludes_known_and_handles_no_candidates(self):
        p = np.array(
            [
                [0.6, 0.25, 0.5],
                [0.7, 0.8, 0.1],
                [0.2, 0.1, 0.8],
                [0.7, 0.25, 0.5],
                [0.9, 0.9, 0.7],
            ]
        )
        weak = np.array(
            [
                [0, np.nan, np.nan],
                [1, np.nan, 0],
                [0, 0, 0],
                [np.nan, np.nan, np.nan],
                [0, 0, np.nan],
            ]
        )
        out = tr._single_positive(p.copy(), weak > 0, ~np.isnan(weak))
        one = np.array([(1 / 3) ** 1.5, 1.0])
        expected = p.copy()
        expected[0, 1:] = (p[0, 1:] / 0.625 + one / one.sum()) / 2
        all_odds = np.array([(7 / 3) ** 1.5, *one])
        expected[3] = (p[3] + all_odds / all_odds.sum()) / 2
        expected[4, -1] = 1 - 1e-4
        np.testing.assert_allclose(out, expected)
        full = tr._single_positive(p.copy(), weak > 0, np.ones_like(weak, bool))
        np.testing.assert_array_equal(full, p)

    def test_boost_support_and_floor(self):
        y = np.zeros((270, 4))
        y[0, 1] = 1
        y[:5, 2] = 1
        y[:25, 3] = 1
        p = np.repeat(np.linspace(1e-4, 1 - 1e-4, len(y))[:, None], 4, axis=1)
        actual = tr._support_boost(p.copy(), y)
        np.testing.assert_array_equal(p[:, 0], actual[:, 0])
        for j, power in enumerate([1.75, 1.25, 0.75], 1):
            expected = 1 - (1 - p[:, j]) ** (1 + power * np.minimum(1, 5 * p[:, j]))
            np.testing.assert_allclose(actual[:, j], np.minimum(1 - 1e-4, expected))
        self.assertTrue((np.diff(actual, axis=0) >= 0).all())
        self.assertTrue((np.diff(actual[:, 1:], axis=1) <= 0).all())

    def test_boundary_and_reuse(self):
        for c, nonempty, changed in [
            (16, True, False),
            (17, False, False),
            (32, True, True),
            (33, False, True),
            (41, True, True),
        ]:
            t = split((self.x, self.y[:, :c]), 9)
            opts = {"nonempty": nonempty, "both_kernels": True}
            ref = nail.prepare_transfer(t.raw, t.ox, c, self.cfg)
            with patch.object(
                tr, "feature_residual", wraps=tr.feature_residual
            ) as solve:
                pair = ref.fit(t.weak, compare_recall=True, **opts)
                self.assertEqual(solve.call_count, 1)
            single = nail.fit_transfer(
                t.raw, t.weak, t.ox, self.cfg, compare_recall=True, **opts
            )
            for key in ("calibrated", "recall"):
                settings = nail.transfer_options(**{key: True})
                separate = nail.fit_transfer(t.raw, t.weak, t.ox, settings, **opts)
                for kernel in ("linear", "gaussian"):
                    for combined in [pair, single]:
                        a = combined[key][kernel]
                        b = separate[kernel]
                        np.testing.assert_array_equal(a.scores(), b.scores())
                        np.testing.assert_array_equal(a.trace, b.trace)
            old, new = pair["calibrated"]["gaussian"], pair["recall"]["gaussian"]
            self.assertEqual(changed, not np.array_equal(old.initial, new.initial))
            for field in ("F", "b", "initial", "offset", "reliability"):
                self.assertFalse(
                    np.shares_memory(getattr(old, field), getattr(new, field))
                )

    def test_masks_and_no_leakage(self):
        t = split((self.x, self.y), 17)
        t = independent_mask(t, 1801)
        hidden = replace(t, y=np.where(t.oy, t.y, 1 - t.y))
        np.testing.assert_array_equal(t.oy, independent_mask(hidden, 1801).oy)
        a = nail.fit_transfer(t.raw, t.weak, t.ox, self.cfg)
        for v, x in enumerate(t.raw):
            x[~t.ox[:, v]] = np.nan
        b = nail.fit_transfer(t.raw, hidden.weak, t.ox, self.cfg)
        np.testing.assert_array_equal(a.scores(), b.scores())
        self.assertTrue((a.trace[:, 1] <= a.trace[:, 0] + 1e-10).all())

    def test_budget_ties(self):
        scores = np.array([0.3, 0.2, 0.2, 0.2, 0.2, 0.1])
        for budget, expected in enumerate([0, 1, 1, 1, 5, 5, 6]):
            self.assertEqual(
                np.count_nonzero(scores > matched_cutoff(scores, budget)), expected
            )
        for bad in [-1, 7, 1.5]:
            with self.assertRaises(ValueError):
                matched_cutoff(scores, bad)

    def test_validation_and_replay(self):
        with self.assertRaises(ValueError):
            nail.transfer_options(recall=1)
        with self.assertRaises(ValueError):
            nail.Options(mode="paper", recall=True)
        self.assertEqual(defaults(recall=True)[10:], tuple(range(1701, 1711)))
        t = split((self.x, self.y), 1)
        with self.assertRaises(ValueError):
            nail.fit_transfer(t.raw, t.weak, t.ox, compare_recall=True)
        out = evaluate(t, 1, "corel5k", nail, recall=True)
        verify(t, 1, "corel5k", out, replay=True, recall=True)
        out["v10"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            verify(t, 1, "corel5k", out, recall=True)


if __name__ == "__main__":
    unittest.main()
