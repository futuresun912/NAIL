"""Synthetic checks of the two label passes and the shared ridge solve."""

import unittest

import numpy as np

from nail import fit_transfer, transfer_options
from nail.data import split
from nail.refine import feature_residual, prepare_views
from nail.start import read_labels
from nail.transfer import _row_adjustment, transfer_start


class TransferTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(316)
        self.x = [self.rng.random((48, d)) for d in (7, 10, 12, 141)]
        self.y = self.rng.integers(2, size=(48, 7)).astype(float)
        self.t = split((self.x, self.y), seed=11)

    def test_defaults_and_ablation_switches(self):
        t = self.t
        cfg = transfer_options()
        self.assertEqual((cfg.ridge, cfg.mu, cfg.iterations), (4, 100, 2))
        a = fit_transfer(t.raw, t.weak, t.ox)
        b = fit_transfer(
            t.raw, t.weak, t.ox, cfg, nonempty=False, propagate=True, sharpen=True
        )
        np.testing.assert_array_equal(a.scores(), b.scores())
        prep, rel = prepare_views(t.raw, t.ox, t.weak)
        np.testing.assert_allclose(a.reliability, rel**4 / np.sum(rel**4))
        p = transfer_start(prep, t.weak, propagate=False)
        self.assertGreater(np.max(abs(p - transfer_start(prep, t.weak))), 1.0e-6)
        uniform = transfer_options(variant="uniform", kernel="linear")
        m = fit_transfer(t.raw, t.weak, t.ox, uniform, sharpen=False, propagate=False)
        np.testing.assert_allclose(m.reliability, 1 / len(t.raw))

    def test_missing_features_and_label_encoding(self):
        for c in (1, 16, 17, 32, 33):
            with self.subTest(c=c):
                t = split((self.x, self.rng.integers(2, size=(48, c))), seed=11)
                xs = [
                    np.where(t.ox[:, v, None], x, np.nan) for v, x in enumerate(t.raw)
                ]
                weak = t.weak
                weak.setflags(write=False)
                model = fit_transfer(t.raw, weak, t.ox, nonempty=True)
                other = fit_transfer(xs, 2 * weak - 1, t.ox, nonempty=True)
                p = model.scores()
                np.testing.assert_allclose(p, other.scores(), atol=1e-12, rtol=0)
                self.assertTrue(((p >= 0) & (p <= 1)).all())
                self.assertTrue((model.trace[:, 1] <= model.trace[:, 0] + 1e-10).all())

    def test_nonempty_rule_scope(self):
        # Partial negative, observed positive, fully hidden, complete, one missing.
        weak = np.array(
            [
                [0, np.nan, np.nan],
                [1, np.nan, 0],
                [np.nan] * 3,
                [0, 0, 0],
                [0, 0, np.nan],
            ]
        )
        y, obs, _ = read_labels(weak)
        warm = np.tile([0.4, 0.2, 0.3], (len(y), 1))
        expected = warm.copy()
        expected[0, 1:] /= 1 - 0.8 * 0.7
        expected[4, 2] = 1 - 1.0e-4
        np.testing.assert_allclose(_row_adjustment(warm, y, obs), expected)
        t = self.t
        prep, _ = prepare_views(t.raw, t.ox, t.weak)
        plain = transfer_start(prep, t.weak)
        adjusted = transfer_start(prep, t.weak, nonempty=True)
        eligible = t.oy.any(1) & ~(t.weak > 0).any(1)
        supported = eligible[:, None] & ~t.oy
        np.testing.assert_array_equal(plain[~supported], adjusted[~supported])
        self.assertTrue(np.any(adjusted[supported] > plain[supported]))

    def test_soft_solve_against_dense_reference(self):
        weak = self.y.copy()
        weak[::2, 1:5] = np.nan
        weak[[0, 23, 47]] = np.nan
        y, obs, prior = read_labels(weak)
        seen = obs.any(1)
        soft = self.rng.normal(size=y.shape)
        # Neither known targets nor entirely unlabeled rows may take a soft value.
        rhs = np.where(obs, y - prior, soft)[seen]
        for overlap in (0, 3, 20):
            with self.subTest(overlap=overlap):
                mask = np.zeros((len(y), 2), bool)
                mask[:24, 0] = True
                mask[24 - overlap :, 1] = True
                prep, _ = prepare_views(self.x[:2], mask, weak)
                k = prep.similarity
                system = k[np.ix_(seen, seen)] + 3 * np.eye(seen.sum())
                expected = k[:, seen] @ np.linalg.solve(system, rhs)
                actual, _ = feature_residual(prep, weak, 3, imputed=soft)
                np.testing.assert_allclose(expected, actual, atol=1e-12, rtol=1e-11)

    def test_invalid_inputs(self):
        t = self.t
        for flag in ("nonempty", "propagate", "sharpen"):
            with self.assertRaises(ValueError):
                fit_transfer(t.raw, t.weak, t.ox, **{flag: "false"})
        for axis in (0, 1):
            mask = t.ox.copy()
            mask.swapaxes(0, axis)[0] = False
            with self.assertRaises(ValueError):
                fit_transfer(t.raw, t.weak, mask)
        prep, _ = prepare_views(t.raw, t.ox, t.weak)
        for bad in [t.weak, t.y[:, :-1]]:
            with self.assertRaises(ValueError):
                feature_residual(prep, t.weak, imputed=bad)


if __name__ == "__main__":
    unittest.main()
