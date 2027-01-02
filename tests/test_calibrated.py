"""Independent checks for posterior adjustment and repeated-mask fitting."""

import unittest
from dataclasses import replace

import numpy as np
from scipy.special import expit, logit

import nail
from experiments.calibrated_controls import controls
from experiments.evidence import defaults, evaluate, verify
from experiments.reuse import compare_memory
from nail.data import split
from nail.refine import feature_residual, prepare_blocks, prepare_views
from nail.transfer import _adjust_mass, transfer_start


class CalibratedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(913)
        self.x = [rng.random((74, d)) for d in (12, 7, 9, 152)]
        self.x[3][:, ::3] = 0
        self.y = (rng.random((74, 44)) < 0.17).astype(float)
        self.o = nail.transfer_options(calibrated=True, seed=1)

    def test_mass_uses_missing_only(self):
        p = np.array([0.2, 0.4, 0.1])
        prob = np.array(
            [[0.99, 0.7, 0.3], [0.7, 0.9, 0.2], [0.1, 0.1, 0.1], [0.01, 0.02, 0.03]]
        )
        z = logit(prob)
        known = np.array([[1, 0, 0], [1, 1, 1], [0, 0, 0], [1, 1, 0]], float)
        adjusted = _adjust_mass(z, known, p)
        expected = z - 0.5 * np.log([2.0, 1.0, 0.3 / 0.7, 1.0])[:, None]
        np.testing.assert_allclose(adjusted, expected)
        self.assertTrue(np.array_equal(z.argsort(), adjusted.argsort()))
        self.assertTrue(np.isfinite(expit(adjusted)).all())

    def test_medium_conditional_odds(self):
        weak = np.full((6, 17), np.nan)
        weak[:5, :4] = [
            [1, 1, 0, np.nan],
            [1, 1, 0, 1],
            [1, np.nan, 0, 1],
            [0, 1, 1, 0],
            [np.nan, 0, 1, 0],
        ]
        weak[0, 4:] = 0
        data, _ = prepare_views([np.ones((6, 2))], np.ones((6, 1)), weak)
        # Constant descriptors give zero feature lift. Use one pseudo-count
        # on each side of the conditional likelihood ratio for label 4.
        prior = np.array([3.5 / 5, 3.5 / 5, 2.5 / 6])
        on = (np.array([2, 1, 0]) + prior) / [3, 2, 3]
        off = (np.array([0, 1, 2]) + prior) / [2, 3, 3]
        odds = np.sqrt(np.prod(on[:2] / off[:2])) * ((1 - on[2]) / (1 - off[2])) ** 0.75
        for adjust in (False, True):
            warm = transfer_start(data, weak, calibrated=True, adjust_mass=adjust)
            updated = odds / np.sqrt((odds / (1 + odds)) / 0.5) if adjust else odds
            self.assertAlmostEqual(warm[0, 3], updated / (1 + updated))
            np.testing.assert_allclose(warm[-1, :3], prior)

    def test_large_row_blend(self):
        weak = np.zeros((10, 33))
        weak[-1] = np.nan
        weak[:9, 17:] = np.nan
        data, _ = prepare_views([np.ones((10, 4))], np.ones((10, 1)), weak)
        old = transfer_start(data, weak, context=True)
        new = transfer_start(data, weak, calibrated=True)
        np.testing.assert_array_equal(old[:-1], new[:-1])
        # On a completely unlabeled row with zero feature lift the two
        # estimates coincide. Test a nonzero lift in the same setting.
        np.testing.assert_array_equal(old[-1], new[-1])
        x = np.array([-1.0, 1.0, 1.0, -1.0])
        weak = np.full((4, 33), np.nan)
        weak[:2, 0] = [1, 0]
        data, _ = prepare_views([x[:, None]], np.ones((4, 1)), weak)
        w = transfer_start(data, weak, calibrated=True)
        # K=x*x', so fitting the first two targets with ridge 4 gives f=-x/6.
        f = -x / 6
        q = 1 / 33
        # All four lifts enter column centering. Only the first two rows
        # get a self-influence correction based on the ridge diagonal.
        corrected = f.copy()
        corrected[:2] += (f[:2] - [0.5, -0.5]) / 4.5
        lift = 6 * corrected / np.sqrt(0.25 + 0.01 * q * q)
        e = expit(lift - 0.5 * np.log(np.exp(lift).mean()))
        a = np.clip(0.5 + 2 * f, 0.5 * e, 1.0)
        np.testing.assert_allclose(w[2:, 0], (0.75 * e + 0.25 * a)[2:])

    def test_compact_fusion_and_fresh_labels(self):
        rng = np.random.default_rng(23)
        for n in (15, 143):
            ox = rng.random((n, 4)) > 0.4
            ox[:, 3] = False
            ox[-1, 3] = True
            ox[~ox.any(1), 0] = True
            x = [rng.random((n, d)) for d in (6, 12, 9, 154)]
            weak = rng.choice([0.0, 1.0, np.nan], size=(n, 39))
            weak[1::2] = np.nan
            weak[-1] = np.nan
            blocks = prepare_blocks(x, ox, fourth_root=True)
            for adaptive in (True, False):
                dense, _ = blocks.combine(weak, adaptive=adaptive)
                packed, _ = blocks.combine(weak, adaptive=adaptive, _compact=True)
                seen = np.isfinite(weak).any(1)
                k = packed.similarity
                np.testing.assert_array_equal(k.train, dense.similarity[seen][:, seen])
                np.testing.assert_array_equal(
                    k.holdout, dense.similarity[~seen][:, seen]
                )
                np.testing.assert_array_equal(k.diagonal(), dense.similarity.diagonal())
                for ridge in (1.0, 8.0):
                    np.testing.assert_allclose(
                        feature_residual(packed, weak, ridge)[0],
                        feature_residual(dense, weak, ridge)[0],
                        atol=1e-12,
                    )
                changed = weak.copy()
                changed[-1, 0] = 0
                with self.assertRaises(ValueError):
                    feature_residual(packed, changed)
            self.assertLessEqual(
                compare_memory(blocks, weak, False)["warm_error"], 1e-12
            )

    def test_reuse_and_missing_value_isolation(self):
        for labels in (6, 16, 17, 32, 33, 44):
            t = split((self.x, self.y[:, :labels]), 1)
            masked = [
                np.where(t.ox[:, v, None], x, np.nan) for v, x in enumerate(t.raw)
            ]
            cached = nail.prepare_transfer(masked, t.ox, labels, self.o)
            changed = t.weak.copy()
            changed[::2] = np.nan
            for weak in (t.weak, changed, t.weak):
                models = cached.fit(weak, both_kernels=True, nonempty=True)
                for k, m in models.items():
                    cfg = replace(self.o, kernel=k)
                    single = nail.fit_transfer(
                        t.raw, 2 * weak - 1, t.ox, cfg, nonempty=True
                    )
                    np.testing.assert_array_equal(m.scores(), single.scores())
                    np.testing.assert_array_equal(m.trace, single.trace)
                    if labels <= 16:
                        old = replace(cfg, calibrated=False, context=True)
                        previous = nail.fit_transfer(
                            t.raw, weak, t.ox, old, nonempty=True
                        )
                        np.testing.assert_array_equal(m.scores(), previous.scores())
            with self.assertRaises(ValueError):
                cached.fit(t.weak[:, 1:])
            with self.assertRaises(ValueError):
                cached.fit(np.full_like(t.weak, np.nan))

    def test_ablations_and_archive_verification(self):
        self.assertEqual(defaults(calibrated=True), (*range(1, 11), *range(1501, 1511)))
        x = self.x + [np.random.default_rng(42).random((74, 1000))]
        for name, labels in [("pascal07", 20), ("corel5k", 44)]:
            t = split((x, self.y[:, :labels]), 1501)
            z = evaluate(t, 1501, name, nail, calibrated=True)
            rows = verify(t, 1501, name, z, replay=True, calibrated=True)
            tests = list(controls(t, name, 1501))
            self.assertEqual(len(tests), 16)
            for task in ("hidden", "holdout"):
                ref = next(r for r in rows if r["task"] == task and r["model"] == "v9")
                test = next(
                    r
                    for r in tests
                    if r["task"] == task
                    and r["condition"] == "clean"
                    and r["variant"] == "full"
                )
                for k in ["hs", "ap", "rs", "f1"]:
                    self.assertAlmostEqual(ref[k], test[k])
            z["v9"][0, 0] = np.nan
            with self.assertRaises(ValueError):
                verify(t, 1501, name, z, calibrated=True)

    def test_option_validation(self):
        for count in [False, 0, -2, 4.0, "3"]:
            with self.assertRaises(ValueError):
                nail.prepare_transfer(self.x, np.ones((74, 4)), count)
        with self.assertRaises(ValueError):
            nail.transfer_options(mode="paper", calibrated=True)
        with self.assertRaises(ValueError):
            nail.transfer_options(calibrated="yes")
