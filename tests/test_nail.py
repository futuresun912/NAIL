"""Correctness, missingness invariance and exact metric checks."""

import unittest

import numpy as np
from scipy.special import expit

from nail.data import DATA, load, split, view_mask
from nail.metrics import metrics
from nail.model import Options, fit, hsic, objective, optimize, prepare, simplex
from nail.start import read_labels


class TestNAIL(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(11)
        self.rng = rng
        self.t = split(
            (
                [rng.normal(size=(70, d)) for d in [8, 9, 11]],
                (rng.random((70, 6)) < 0.3).astype(float),
            ),
            7,
        )
        self.prep = prepare(self.t.raw, self.t.ox)

    def test_masks(self):
        t = self.t
        self.assertTrue(t.ox.any(1).all())
        self.assertTrue((t.ox.sum(0) == 35).all())
        self.assertTrue((t.oy.astype(int) + t.hidden + t.holdout == 1).all())
        for lab in (0, 1):
            eligible = (t.y == lab) & t.train[:, None]
            np.testing.assert_array_equal(
                (eligible & t.hidden).sum(0), eligible.sum(0) // 2
            )
        with self.assertRaises(ValueError):
            view_mask(100, 2, 0.51, self.rng)

    def test_hidden_data_cannot_affect_fit(self):
        t = self.t
        xs = [x.copy() for x in t.raw]
        for v, x in enumerate(xs):
            x[~t.ox[:, v]] = np.nan
        y = t.y.copy()
        y[~t.oy] = 1 - y[~t.oy]
        weak = np.where(t.oy, 2 * y - 1, np.nan)
        for mode in ("enhanced", "paper", "bias"):
            cfg = Options(mode=mode, iterations=4)
            a = fit(t.raw, t.weak, t.ox, cfg)
            b = fit(xs, weak, t.ox, cfg)
            np.testing.assert_allclose(a.scores(), b.scores(), atol=1e-13)
            self.assertTrue((a.trace[:, 1] <= a.trace[:, 0] + 1e-12).all())
            self.assertTrue((a.F >= 0).all() and all((u >= 0).all() for u in a.U))
            self.assertAlmostEqual(a.alpha.sum(), 1)
            np.testing.assert_allclose(np.linalg.norm(a.beta, axis=1), 1)
            np.testing.assert_array_equal(np.diag(a.beta), 0)
            if mode == "enhanced":
                np.testing.assert_allclose(a.F.sum(1), a.F.shape[1])
            if mode == "paper":
                self.assertTrue(np.all(a.scores() >= 0.5))

    def test_gradient(self):
        rng = self.rng
        alpha = np.array([0.1, 0.3, 0.6])
        beta = rng.random((4, 4))
        np.fill_diagonal(beta, 0)
        beta /= np.linalg.norm(beta, axis=1, keepdims=True)
        y, obs, _ = read_labels(self.t.weak)
        sign = (2 * y - 1) * obs
        params = [
            rng.normal(size=shape) * 0.25
            for shape in [(70, 4), (4, 8), (4, 9), (4, 11), (4, 6), (6,)]
        ]
        for kernel in ["linear", "gaussian"]:
            for variant in ["full", "squared", "no_hsic", "bce"]:
                o = Options(kernel=kernel, sigma=0.7, variant=variant, lam=1.7, mu=3.5)

                def fun(ps, grad=False, o=o):
                    return objective(
                        self.prep, sign, (ps[0], ps[1:-1], ps[-1]), alpha, beta, o, grad
                    )

                _, _, _, (gf, gu, gb) = fun(params, True)
                for i, g in enumerate([gf, *gu, gb]):
                    delta = rng.normal(size=g.shape)
                    delta /= np.linalg.norm(delta)
                    up, down = params.copy(), params.copy()
                    up[i] = params[i] + 1e-5 * delta
                    down[i] = params[i] - 1e-5 * delta
                    estimate = (fun(up)[0] - fun(down)[0]) / 2e-5
                    self.assertAlmostEqual(estimate, np.sum(g * delta), delta=1e-6)

    def test_ties_and_empty_rows(self):
        y = np.array([[1, 0, 0, 1], [0, 0, 0, 0]])
        p = np.array([[0.5, 0.5, 0.1, 0.99], [0.1, 0.1, 0.6, 0.2]])
        mask = np.array([[1, 1, 1, 0], [1, 1, 1, 1]], bool)
        r = metrics(y, p, mask)
        self.assertEqual(r["entries"], 7)
        self.assertEqual(r["mixed"], 1)
        self.assertAlmostEqual(r["hs"], 5 / 7)
        self.assertAlmostEqual(r["ap"], 0.5)
        self.assertAlmostEqual(r["rs"], 0.5)
        self.assertAlmostEqual(r["auc"], 0.75)
        self.assertTrue(np.isnan(metrics(y, p, ~mask)["ap"]))

    def test_rank_metrics_against_slow_definition(self):
        rng = self.rng
        p = np.round(rng.random((90, 12)), 1)
        y = rng.random(p.shape) > 0.7
        mask = rng.random(p.shape) > 0.3
        scores = metrics(y, p, mask)
        vals = []
        for lab, s, m in zip(y, p, mask):
            a, b = s[lab & m], s[~lab & m]
            if not len(a) or not len(b):
                continue
            diff = a[:, None] - b
            ap = np.mean([(a >= v).sum() / (s[m] >= v).sum() for v in a])
            vals.append(
                [ap, (diff > 0).mean(), (diff > 0).mean() + 0.5 * (diff == 0).mean()]
            )
        np.testing.assert_allclose(
            [scores[k] for k in ("ap", "rs", "auc")], np.mean(vals, 0)
        )

    def test_rank_one_and_constant_data(self):
        xs = [np.zeros((5, 4)), np.ones((5, 3))]
        weak = np.array([[0.0, np.nan]] * 5)
        m = fit(xs, weak, np.ones((5, 2), bool), Options(ratio=0.2))
        self.assertTrue(np.isfinite(m.scores()).all())
        self.assertTrue(np.isfinite(m.beta).all())
        self.assertEqual(m.F.shape, (5, 1))
        with self.assertRaises(ValueError):
            fit(xs, weak, np.zeros((5, 2), bool))
        with self.assertRaises(ValueError):
            read_labels(np.full((2, 2), np.nan))

    def test_label_gauge(self):
        f = simplex(self.rng.normal(size=(10, 5)))
        U = [self.rng.normal(size=(5, d)) for d in (3, 4, 8)]
        shift = U[-1].min(0)
        adjusted = U[:-1] + [U[-1] - shift]
        np.testing.assert_allclose(
            expit(f @ U[-1]), expit(f @ adjusted[-1] + 5 * shift)
        )
        for k in ["linear", "gaussian"]:
            o = Options(kernel=k)
            beta = np.ones((3, 3)) - np.eye(3)
            self.assertAlmostEqual(
                hsic(U, beta, o)[0], hsic(adjusted, beta, o)[0], places=11
            )

    def test_density_rule(self):
        from nail.decision import observed_density_cutoff

        p = np.array([[0.1, 0.2, 0.35], [0.4, 0.7, 0.75]])
        weak = np.array([[0.0, np.nan, 1.0], [np.nan, np.nan, np.nan]])
        mask = np.isnan(weak)
        self.assertEqual(observed_density_cutoff(p, weak, mask), 0.4)
        with self.assertRaises(ValueError):
            observed_density_cutoff(p, weak, ~mask)

    def test_wide_observed_rows(self):
        x = self.rng.random((36, 140))
        y = self.rng.integers(2, size=(36, 20)).astype(float)
        t = split(([x, self.rng.random((36, 7))], y), 1)
        a = fit(t.raw, t.weak, t.ox, Options(iterations=3))
        x0 = t.raw[0].copy()
        x0[~t.ox[:, 0]] = np.nan
        b = fit([x0, t.raw[1]], t.weak, t.ox, Options(iterations=3))
        np.testing.assert_allclose(a.scores(), b.scores())
        with self.assertRaises(ValueError):
            fit(t.raw, t.weak, t.ox * 2, Options(iterations=1))

    @unittest.skipUnless(
        (DATA / "emotions" / "emotions_Label.mat").exists(),
        "Prepare Emotions to run this integration test",
    )
    def test_real_dataset(self):
        t = split(load("emotions"), 1)
        self.assertEqual(t.y.sum(), 1108)
        self.assertEqual(t.hidden.sum(), 1242)
        self.assertEqual(t.holdout.sum(), 1068)
        y = optimize(prepare(t.raw, t.ox), t.weak, Options(seed=1)).scores()
        self.assertTrue(np.isfinite(y).all())


if __name__ == "__main__":
    unittest.main()
