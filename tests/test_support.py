"""Likelihood ratios, fixed-design gradients, masks, controls and v7 replay."""

import unittest
from dataclasses import replace

import numpy as np
from scipy.special import expit, logit

import nail
from nail.data import split
from nail.model import initialize, objective, support_design
from nail.refine import estimates, prepare_blocks, prepare_views
from nail.transfer import _log_evidence, transfer_start


class SupportTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(300)
        self.views = [rng.random((75, c)) for c in (12, 7, 17)]
        self.labels = (rng.random((75, 43)) < 0.15).astype(float)
        self.cfg = nail.transfer_options(support=True, seed=1)

    def test_conditional_odds(self):
        # Labels 1 and 2 have different missing rows. The denominator must
        # count joint observations with negative values of the target.
        weak = np.full((6, 17), np.nan)
        weak[:5, :4] = [
            [1, 1, 0, np.nan],
            [1, 1, 0, 1],
            [1, np.nan, 0, 1],
            [0, 1, 1, 0],
            [np.nan, 0, 1, 0],
        ]
        prep, _ = prepare_views([np.ones((6, 4))], np.ones((6, 1)), weak)
        w = transfer_start(prep, weak, support=True)
        p = np.array([3.5, 3.5, 2.5]) / [5, 5, 6]
        yes = ([2, 1, 0] + 5 * p) / [7, 6, 7]
        no = ([0, 1, 2] + 5 * p) / [6, 7, 7]
        ratio = (
            np.sqrt(np.prod(yes[:2] / no[:2])) * ((1 - yes[2]) / (1 - no[2])) ** 0.75
        )
        self.assertAlmostEqual(w[0, 3], ratio / (1 + ratio), places=13)
        np.testing.assert_allclose(w[-1, :3], p)
        np.testing.assert_allclose(w[:, 4:], 0.5)

    def test_robust_center_only(self):
        weak = np.full((4, 32), np.nan)
        weak[:2, 0] = [1, 0]
        terms = estimates(weak)
        f = np.zeros_like(weak)
        f[:, 0] = [0.7, -0.5, 0.3, -0.2]
        raw = _log_evidence(terms, np.zeros(4), 4.0, np.zeros_like(f), f, support=True)
        lift = (6 * f[:, 0] / np.sqrt(0.28)).clip(-8, 8)
        center = np.log(np.exp(lift.clip(-2, 2)).mean())
        np.testing.assert_allclose(raw[:, 0], expit(lift - center), atol=1e-14)

    def test_design_limits(self):
        warm = np.array([[0, 0.5, 1.0]])
        prior = np.array([1e-8, 1 / 16, 0.25])
        for q, v in [(0.05, 1.0), (0.5, 1.0), (0.75, 0.25), (1.0, 0)]:
            a, h = support_design(warm, prior, q)
            np.testing.assert_allclose(a, 1 - 8 * v * warm)
            np.testing.assert_allclose(h, 1 + v * np.array([63, 3, 1]))

    def test_directional_derivative(self):
        t = split((self.views, self.labels), seed=10)
        prep, rel = prepare_views(t.raw, t.ox, t.weak)
        w = transfer_start(prep, t.weak, support=True)
        F, U, b = initialize(prep, t.weak, self.cfg, w, True)
        offset = logit(0.02 + 0.96 * w) / 2.7 - F @ U[-1] - b
        sign = np.nan_to_num(2 * t.weak - 1)
        design = 1 - 8 * w
        beta = (1 - np.eye(4)) / np.sqrt(3)
        h = np.linspace(-1, 1, len(b))
        for variant in ("full", "squared", "bce"):
            cfg = replace(self.cfg, variant=variant)
            gb = objective(
                prep, sign, (F, U, b), rel, beta, cfg, True, offset, bias_basis=design
            )[3][-1]

            def value(eps, cfg=cfg):
                return objective(
                    prep,
                    sign,
                    (F, U, b),
                    rel,
                    beta,
                    cfg,
                    False,
                    offset + eps * h * design,
                )[0]

            numeric = (value(1e-5) - value(-1e-5)) / 2e-5
            self.assertAlmostEqual(numeric, gb @ h, delta=2e-6)

    def test_clipped_step_and_offset(self):
        t = split((self.views, self.labels), seed=5, s=0.35)
        cfg = replace(self.cfg, variant="bce", iterations=1)
        prep, rel = prepare_views(t.raw, t.ox, t.weak)
        warm = transfer_start(prep, t.weak, support=True)
        model = nail.optimize(
            prep, t.weak, cfg, warm, reliability=rel, residual=1.0, canonical=True
        )
        y, mask, p = estimates(t.weak)[:3]
        q = mask[mask.any(1)].mean()
        design = 1 - 32 * (1 - q) ** 2 * warm
        inv = 1 / (p * (1 - p))
        direction = (
            2
            / len(y)
            * np.sum((model.initial - y) * mask * design, 0)
            * inv
            / inv.mean()
        )
        limit = 0.04 * q * np.sqrt(len(p))
        self.assertGreater(np.linalg.norm(direction), limit)
        step = model.trace[0, 2] * direction * limit / np.linalg.norm(direction)
        raw = logit(0.02 + 0.96 * warm) / 2.7
        F, U, b = initialize(prep, t.weak, cfg, warm, True)
        np.testing.assert_allclose(model.b + model.U[-1].sum(0), b - step, atol=1e-12)
        np.testing.assert_allclose(
            model.offset, raw - (F @ U[-1] + b) - step * (design - 1), atol=1e-12
        )

    def test_masks_regimes_and_shared_kernels(self):
        for c in (6, 16, 17, 32, 33, 43):
            t = split((self.views, self.labels[:, :c]), seed=22)
            weak = t.weak
            weak[:, -1] = np.nan
            masked = [
                np.where(t.ox[:, v, None], x, np.nan) for v, x in enumerate(t.raw)
            ]
            both = nail.fit_transfer(t.raw, weak, t.ox, self.cfg, both_kernels=True)
            for kernel, m in both.items():
                cfg = replace(self.cfg, kernel=kernel)
                alt = nail.fit_transfer(masked, 2 * weak - 1, t.ox, cfg)
                np.testing.assert_array_equal(alt.scores(), m.scores())
                self.assertTrue(np.isfinite(m.scores()).all())
                self.assertTrue((m.trace[:, 1] <= m.trace[:, 0] + 1e-10).all())
                v6 = nail.fit_transfer(
                    t.raw, weak, t.ox, replace(cfg, support=False, balanced=True)
                )
                self.assertEqual(
                    np.array_equal(v6.initial, m.initial), not 16 < c <= 32
                )
                self.assertEqual(np.array_equal(v6.scores(), m.scores()), c <= 16)

    def test_sweep_and_replay(self):
        from experiments.evidence import evaluate, summarize, verify
        from experiments.sweep import evaluate_evidence, variants
        from experiments.transfer import score

        t = split((self.views, self.labels), seed=1101)
        z = evaluate(t, 1101, "synthetic", nail, support=True)
        rows = verify(t, 1101, "synthetic", z, replay=True, support=True)
        self.assertEqual(len(summarize(rows, support=True)), 6)
        z["v7"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            verify(t, 1101, "synthetic", z, support=True)
        blocks = prepare_blocks(t.raw, t.ox)
        result = list(evaluate_evidence(t, 1101, blocks, support=True))
        self.assertEqual(len(result), 1 + len(variants(False, support=True)))
        for row in result:
            label = row["variant"]
            if label == "start":
                continue
            old = label in ("v6", "v6_squared")
            variant = {"v6": "full", "v6_squared": "squared"}.get(label, label)
            cfg = nail.transfer_options(
                kernel="linear",
                seed=1101,
                variant=variant,
                balanced=old,
                support=not old,
            )
            m = nail.fit_transfer(t.raw, t.weak, t.ox, cfg)
            for key, value in score(t, m.scores(), t.hidden).items():
                self.assertAlmostEqual(value, row[key])

    def test_options(self):
        for kw in (
            {"support": "False"},
            {"mode": "paper", "support": True},
            {"variant": "constant_head"},
        ):
            with self.assertRaises(ValueError):
                nail.Options(**kw)
        t = split((self.views, self.labels), seed=3)
        with self.assertRaises(ValueError):
            nail.fit(t.raw, t.weak, t.ox, self.cfg)

    def test_pascal_oracle_uses_whole_ties(self):
        from experiments.pascal_diagnostic import maximum_correct

        rng = np.random.default_rng(15)
        for n in (0, 1, 3, 19, 101):
            p = rng.integers(0, 6, n) / 5
            y = rng.integers(0, 2, n)
            brute = max(np.sum((p > cut) == y) for cut in np.r_[-1.0, p])
            self.assertEqual(maximum_correct(y, p), brute)
        self.assertEqual(maximum_correct([1, 0], [0.3, 0.3]), 1)
        with self.assertRaises(ValueError):
            maximum_correct([0], [np.nan])
