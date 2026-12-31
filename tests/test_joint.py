"""Analytic direction, data isolation and paired v5 replay checks."""

import unittest
from dataclasses import replace

import numpy as np
from scipy.special import logit

import nail
from experiments.evidence import evaluate, summarize, verify
from experiments.frequency import by_support
from nail.data import split
from nail.model import initialize, simplex
from nail.refine import prepare_views
from nail.transfer import transfer_start


class JointTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(7)
        self.xs = [rng.normal(size=(78, k)) for k in (9, 13)]
        self.y = (rng.random((78, 39)) < np.linspace(0, 1, 39)).astype(float)
        self.config = nail.transfer_options(joint=True, seed=9)

    def test_first_step(self):
        t = split((self.xs, self.y), 14)
        w = t.weak
        w[:, 6] = np.nan
        prep, rel = prepare_views(t.raw, t.ox, w, sharpen=True)
        warm = transfer_start(prep, w, evidence=True)
        # BCE with coefficient 1/2, no HSIC. Compute the two gradients
        # directly from the initial probabilities, including an unseen label.
        o = replace(self.config, iterations=1, variant="bce", mu=0)
        F, U, b = initialize(prep, w, o, warm, canonical=True)
        m = nail.optimize(
            prep, w, o, warm, reliability=rel, residual=1.0, canonical=True
        )
        step = m.trace[0, 2]
        n, _k = F.shape
        d = np.nan_to_num(m.initial - w) / 2
        g = F.T @ d
        g -= g.mean(axis=0)
        p = (np.nansum(w, axis=0) + 0.5) / (np.isfinite(w).sum(0) + 1)
        inv = 1 / (p * (1 - p))
        expected = U[-1] - step * g / (0.25 * n)
        expected_b = b - step * (d.sum(0) / (0.25 * n)) * (inv / inv.mean())
        # Undo the gauge change used to return nonnegative factors.
        np.testing.assert_allclose(m.U[-1] - m.U[-1].mean(0), expected, atol=1e-12)
        np.testing.assert_allclose(m.b + m.U[-1].sum(0), expected_b, atol=1e-12)
        np.testing.assert_allclose(
            logit(m.scores()), m.F @ expected + expected_b + m.offset, atol=1e-12
        )

    def test_masking_and_boundary(self):
        for c in (6, 32, 33, 39):
            t = split((self.xs, self.y[:, :c]), 4)
            w = t.weak
            w[:, 2] = np.nan
            masked = [
                np.where(t.ox[:, i, None], x, np.nan) for i, x in enumerate(t.raw)
            ]
            v4 = nail.fit_transfer(
                t.raw, w, t.ox, replace(self.config, joint=False), evidence=True
            )
            m = nail.fit_transfer(t.raw, w, t.ox, self.config)
            b = nail.fit_transfer(masked, 2 * w - 1, t.ox, self.config, evidence=True)
            np.testing.assert_array_equal(m.initial, v4.initial)
            np.testing.assert_array_equal(m.scores(), b.scores())
            self.assertTrue(np.isfinite(m.scores()).all())
            self.assertTrue(np.all(m.trace[:, 1] <= m.trace[:, 0] + 1.0e-10))
            self.assertEqual(np.array_equal(m.scores(), v4.scores()), c <= 32)
        for bad in (
            {"joint": 1},
            {"mode": "paper", "joint": True},
            {"variant": "no_bias_scaling"},
        ):
            with self.assertRaises(ValueError):
                nail.transfer_options(**bad)

    def test_shared_kernels(self):
        from unittest.mock import patch

        t = split((self.xs, self.y), 6)
        for cfg in (self.config, replace(self.config, variant="uniform")):
            inputs = (t.raw, t.weak, t.ox)
            kw = {"nonempty": True, "noise": 37, "residual": 0.7}
            with patch("nail.transfer.transfer_start", wraps=transfer_start) as start:
                models = nail.fit_transfer(*inputs, cfg, both_kernels=True, **kw)
                start.assert_called_once()
            self.assertEqual(set(models), {"gaussian", "linear"})
            for kernel, m in models.items():
                ref = nail.fit_transfer(*inputs, replace(cfg, kernel=kernel), **kw)
                np.testing.assert_array_equal(m.scores(), ref.scores())
                np.testing.assert_array_equal(m.trace, ref.trace)
            for field in ("F", "alpha", "beta", "reliability", "offset", "initial"):
                a, b = (getattr(m, field) for m in models.values())
                self.assertFalse(np.shares_memory(a, b))
        with self.assertRaises(ValueError):
            nail.fit_transfer(*inputs, both_kernels="yes")

    def test_projection_matches_sort(self):
        rng = np.random.default_rng(3)
        for k in (1, 4, 40, 201):
            x = rng.normal(size=(110, k))
            x[:55] *= 0.01
            u = np.sort(x, axis=1)[:, ::-1]
            t = ((u.cumsum(1) - k) / np.arange(1, k + 1)).max(1)
            np.testing.assert_allclose(
                simplex(x), np.maximum(x - t[:, None], 0), atol=1e-13
            )

    def test_replay(self):
        trial = split((self.xs, self.y), 701)
        z = evaluate(trial, 701, "synthetic", nail, True)
        rows = verify(trial, 701, "synthetic", z, True, joint=True)
        self.assertEqual(len(summarize(rows, joint=True)), 6)
        for field in ("v4_trace", "v5_trace"):
            with self.assertRaises(ArithmeticError):
                verify(
                    trial,
                    701,
                    "synthetic",
                    dict(z, **{field: np.array([[1.0, 2.0, 1.0, 0.0]])}),
                    joint=True,
                )
        z["v5"][0, 0] *= 0.5
        with self.assertRaises(AssertionError):
            verify(trial, 701, "synthetic", z, True, joint=True)

    def test_positive_ranking(self):
        w = np.full((25, 4), np.nan)
        w[1:7, 1] = 1
        w[1:, 2] = 1
        y = np.zeros_like(w)
        y[0, 0:2] = 1
        mask = np.isnan(w)
        scores = np.zeros_like(w)
        scores[0] = [0.4, 0.6, 0.1, 0.4]
        a, b = by_support(w, y, scores, mask)
        self.assertEqual(
            (a["support"], a["win_fraction"], a["recall"]), ("0-5", 0.5, 0.0)
        )
        self.assertEqual(
            (b["support"], b["win_fraction"], b["recall"]), ("6-20", 1.0, 1.0)
        )


if __name__ == "__main__":
    unittest.main()
