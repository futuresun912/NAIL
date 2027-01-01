"""Regression tests using synthetic data independent of any benchmark downloads."""

import unittest

import numpy as np

from nail import Options, fit_refined, refined_options
from nail.data import split
from nail.model import initialize, objective
from nail.refine import conditional, feature_residual, prepare_views, refined_start
from nail.start import read_labels


class RefinedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(71)
        self.rng = rng
        self.x = [rng.normal(size=(61, d)) for d in (8, 17)]
        self.y = (rng.random((61, 6)) < 0.25).astype(float)
        self.t = split((self.x, self.y), seed=7)

    def test_refined_defaults(self):
        a = refined_options(seed=1, kernel="linear")
        self.assertEqual(
            (a.ridge, a.mu, a.iterations, a.seed, a.kernel),
            (8.0, 100.0, 6, 1, "linear"),
        )
        t = self.t
        p = fit_refined(t.raw, t.weak, t.ox).scores()
        q = fit_refined(t.raw, t.weak, t.ox, refined_options()).scores()
        np.testing.assert_array_equal(p, q)
        with self.assertRaises(ValueError):
            fit_refined(t.raw, np.ones(len(t.y)), t.ox)

    def test_block_solver(self):
        # Zero, one and two shared training rows, then a dense overlap.
        for bridge in [0, 1, 2, 21]:
            ox = np.zeros((61, 2), bool)
            ox[:30, 0] = True
            ox[30 - bridge :, 1] = True
            w = self.y.copy()
            w[58:] = np.nan
            w[::3, 1] = np.nan
            prep, _ = prepare_views(self.x, ox, w)
            y, obs, prior = read_labels(w)
            seen = obs.any(1)
            K = prep.similarity
            b = np.linalg.solve(
                K[np.ix_(seen, seen)] + 8 * np.eye(seen.sum()),
                ((y - prior) * obs)[seen],
            )
            f = K[:, seen] @ b * (seen.sum() / obs.sum(0))
            np.testing.assert_allclose(
                feature_residual(prep, w)[0], f, atol=1e-12, rtol=1e-11
            )

    def test_compact_schur(self):
        for overlap in (0, 1, 4, 30):
            ox = np.zeros((61, 2), bool)
            ox[:30, 0] = True
            ox[30 - overlap :, 1] = True
            w = self.y.copy()
            w[::6] = np.nan
            w[29] = np.nan
            w[1::3, 0] = np.nan
            old, _ = prepare_views(self.x, ox, w)
            new, _ = prepare_views(self.x, ox, w, _compact=True)
            self.assertEqual(isinstance(new.similarity, np.ndarray), overlap == 30)
            for soft in (None, self.y):
                a = feature_residual(old, w, imputed=soft)[0]
                b = feature_residual(new, w, imputed=soft)[0]
                np.testing.assert_array_equal(a, b)

    def test_batched_conditioning(self):
        w = self.t.weak
        y, obs, pr = read_labels(w)
        known = obs.astype(float)
        cov = ((y - pr) * known).T @ ((y - pr) * known) / np.maximum(known.T @ known, 1)
        sd = np.sqrt(np.maximum(np.diag(cov), 0.01))
        C = cov / sd[:, None] / sd
        np.fill_diagonal(C, 1.0)
        e, V = np.linalg.eigh(C)
        A = (V * np.maximum(e, 0.01)) @ V.T + 0.1 * np.eye(len(e))
        f = self.rng.normal(size=w.shape)
        z = conditional(w, f, 0.1, 0.5)
        for i in range(len(w)):
            ix = np.flatnonzero(obs[i])
            r = (y[i] - pr - 0.5 * f[i]) / sd
            expect = np.linalg.solve(A[np.ix_(ix, ix)], r[ix]) @ A[ix] * sd
            np.testing.assert_allclose(z[i], expect * ~obs[i], atol=1e-10)

    def test_masks_and_variants(self):
        for c in (6, 16, 17, 32, 33, 70):
            t = split(
                (
                    [self.rng.random((61, 151)), self.x[0]],
                    self.rng.integers(2, size=(61, c)),
                ),
                7,
            )
            x = [np.where(t.ox[:, i, None], v, np.nan) for i, v in enumerate(t.raw)]
            for variant in ("full", "uniform"):
                cfg = Options(kernel="linear", variant=variant, iterations=2, ridge=8)
                a = fit_refined(t.raw, t.weak, t.ox, cfg)
                b = fit_refined(x, np.where(t.oy, 2 * t.y - 1, np.nan), t.ox, cfg)
                np.testing.assert_allclose(a.scores(), b.scores(), atol=1e-12)
                np.testing.assert_allclose(a.F.sum(1), a.F.shape[1], atol=1e-9)
                np.testing.assert_allclose(a.alpha.sum(), 1)
                self.assertTrue(np.all(a.trace[:, 1] <= a.trace[:, 0] + 1e-10))
                if variant == "uniform":
                    np.testing.assert_allclose(a.reliability, 0.5)

    def test_offset_gradient(self):
        t = self.t
        prep, rel = prepare_views(t.raw, t.ox, t.weak)
        warm = refined_start(prep, t.weak)
        o = Options()
        F, U, b = initialize(prep, t.weak, o, warm, True)
        offset = self.rng.normal(size=t.y.shape)
        sign = np.where(t.oy, 2 * t.y - 1, 0.0)
        beta = (1.0 - np.eye(3)) / np.sqrt(2)
        idx = np.flatnonzero(sign)

        def obj(f, grad):
            return objective(prep, sign, (f, U, b), rel, beta, o, grad, offset, idx)

        d = self.rng.normal(size=F.shape)
        _, _, _, (g, _, _) = obj(F, True)
        eps = 1e-6
        approx = (obj(F + eps * d, False)[0] - obj(F - eps * d, False)[0]) / (2 * eps)
        self.assertAlmostEqual(approx, float(np.sum(g * d)), places=6)

    def test_rank_one_and_no_positives(self):
        t = self.t
        w = t.weak
        w[:, 0] = np.nan
        w[np.isfinite(w)] = 0
        m = fit_refined([np.ones_like(x) for x in t.raw], w, t.ox, Options(ratio=0.1))
        self.assertTrue(np.isfinite(m.scores()).all())
        self.assertEqual(m.F.shape[1], 1)
        with self.assertRaises(ValueError):
            fit_refined(t.raw, w, t.ox, residual=1.2)
        with self.assertRaises(ValueError):
            fit_refined(t.raw, w, t.ox, width=0)


if __name__ == "__main__":
    unittest.main()
