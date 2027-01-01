"""Check the v6 initializer, update and evaluation controls independently."""

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np
from scipy.special import logit

import nail
from nail.data import split
from nail.refine import prepare_blocks, prepare_views
from nail.transfer import transfer_start


class BalancedTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(23)
        self.xs = [rng.random((60, d)) for d in (12, 17, 8)]
        self.y = (rng.random((60, 36)) < 0.2).astype(float)
        self.o = nail.transfer_options(balanced=True, seed=2)

    def test_coverage_and_floor(self):
        weak = np.full_like(self.y, np.nan)
        weak[0] = 0
        weak[1, :27] = 1
        weak[2, :9] = 0
        prep = nail.prepare(self.xs, np.ones((60, 3)))
        # Force the additive score below zero to isolate the lower bound.
        with (
            patch("nail.transfer._association", return_value=(np.zeros((36, 36)), 1)),
            patch(
                "nail.transfer.feature_residual",
                return_value=(-np.ones_like(weak), None),
            ),
            patch(
                "nail.transfer._log_evidence", return_value=np.full_like(weak, 0.6)
            ) as evidence,
        ):
            actual = transfer_start(prep, weak, balanced=True)
            self.assertAlmostEqual(evidence.call_args.kwargs["coverage"], 2 / 3)
        p = np.repeat([1.5 / 4, 1.5 / 3, 0.5 / 2], [9, 18, 9])
        expected = np.full_like(weak, 0.45)
        expected[0] += 0.25 * p
        expected[1] += 0.125 * p
        np.testing.assert_allclose(actual, expected, atol=1e-14, rtol=0)

    def test_intercept_step(self):
        weak = np.full_like(self.y, np.nan)
        weak[:30, :18] = self.y[:30, :18]
        weak[:10, 18:] = 0
        prep = nail.prepare(self.xs, np.ones((60, 3)))
        cfg = replace(self.o, iterations=1, variant="bce")
        m = nail.optimize(
            prep, weak, cfg, np.full_like(weak, 0.8), residual=1.0, canonical=True
        )
        p = (np.nansum(weak, axis=0) + 0.5) / (np.isfinite(weak).sum(0) + 1)
        inv = 1 / (p * (1 - p))
        direction = (
            2 * np.nansum(m.initial - weak, axis=0) / len(weak) * inv / inv.mean()
        )
        rms = np.sqrt(np.mean(direction**2))
        limit = 0.04 * (10 + 20 * 0.5) / 30
        self.assertGreater(rms, limit)
        # Undo the final nonnegative shift using the zero-sum contrasts.
        expected = logit(m.initial).mean(0) - m.trace[0, 2] * direction * limit / rms
        np.testing.assert_allclose(m.b + m.U[-1].sum(0), expected, atol=1e-12, rtol=0)
        inactive = replace(cfg, lam=0.0)
        warm = np.full_like(weak, 0.4)
        a = nail.optimize(prep, weak, inactive, warm)
        b = nail.optimize(
            prep, weak, replace(inactive, balanced=False, joint=True), warm
        )
        np.testing.assert_array_equal(a.scores(), b.scores())

    def test_masks_kernels_and_boundary(self):
        with self.assertRaises(ValueError):
            nail.transfer_options(balanced="False")
        with self.assertRaises(ValueError):
            nail.Options(mode="paper", balanced=True)
        for c in (16, 32, 33):
            t = split((self.xs, self.y[:, :c]), seed=2)
            w = t.weak
            w[:, -1] = np.nan
            masked = [
                np.where(t.ox[:, i, None], x, np.nan) for i, x in enumerate(t.raw)
            ]
            pair = nail.fit_transfer(t.raw, w, t.ox, self.o, both_kernels=True)
            for kernel, model in pair.items():
                o = replace(self.o, kernel=kernel)
                other = nail.fit_transfer(masked, 2 * w - 1, t.ox, o)
                np.testing.assert_array_equal(model.scores(), other.scores())
                self.assertTrue(np.isfinite(model.scores()).all())
                v5 = nail.fit_transfer(
                    t.raw, w, t.ox, replace(o, joint=True, balanced=False)
                )
                if c <= 32:
                    np.testing.assert_array_equal(model.scores(), v5.scores())
                else:
                    self.assertGreater(np.max(abs(model.initial - v5.initial)), 1e-5)

    def test_sweep_controls(self):
        from experiments.sweep import evaluate_evidence, summarize
        from experiments.transfer import score

        t = split((self.xs, self.y), seed=2)
        rows = list(evaluate_evidence(t, 2, prepare_blocks(t.raw, t.ox), balanced=True))
        self.assertEqual(len(rows), 10)
        by_name = {r["variant"]: r for r in rows}
        prep, rel = prepare_views(t.raw, t.ox, t.weak, sharpen=True)
        warm = transfer_start(prep, t.weak, balanced=True)
        for var in ("full", "squared"):
            v5 = nail.transfer_options(seed=2, kernel="linear", joint=True, variant=var)
            old = nail.fit_transfer(t.raw, t.weak, t.ox, v5)
            unbounded = nail.optimize(
                prep, t.weak, v5, warm, residual=1.0, canonical=True, reliability=rel
            )
            cases = {
                "v5" if var == "full" else "v5_squared": old,
                "uncapped" if var == "full" else "squared_uncapped": unbounded,
                var: nail.fit_transfer(
                    t.raw, t.weak, t.ox, replace(v5, joint=False, balanced=True)
                ),
            }
            for name, m in cases.items():
                for k, value in score(t, m.scores(), t.hidden).items():
                    self.assertAlmostEqual(by_name[name][k], value)
        sweep = [dict(r, missing_pct=p) for p in range(10, 51, 10) for r in rows]
        self.assertEqual(len(summarize(sweep, [2], balanced=True)), 50)
        for bad in (sweep[:-1], sweep + [sweep[0]]):
            with self.assertRaises(ValueError):
                summarize(bad, [2], balanced=True)

    def test_balanced_replay(self):
        from experiments.evidence import evaluate, summarize, verify

        t = split((self.xs, self.y), seed=901)
        z = evaluate(t, 901, "synthetic", nail, balanced=True)
        rows = verify(t, 901, "synthetic", z, replay=True, balanced=True)
        self.assertEqual(len(summarize(rows, balanced=True)), 6)
        z["v6_trace"][0, 2] = 0.0
        with self.assertRaises(ArithmeticError):
            verify(t, 901, "synthetic", z, balanced=True)

    def test_paired_split_summary(self):
        from experiments.balanced_pairs import contrast, index

        draws = np.array([[0, 0, 0], [1, 1, 1], [2, 2, 2]])
        full = np.array([0.3, 0.6, 0.5])
        control = np.array([0.5, 0.4, 0.5])
        r = contrast(full, control, draws)
        self.assertAlmostEqual(r["delta"], 0)
        self.assertAlmostEqual(r["low"], -0.19)
        self.assertAlmostEqual(r["high"], 0.19)
        self.assertEqual((r["wins"], r["ties"], r["losses"]), (1, 1, 1))
        with self.assertRaises(ValueError):
            index([{"seed": 1, "task": "hidden"}] * 2, "task")
        with self.assertRaises(ValueError):
            contrast(full + np.nan, control, draws)
