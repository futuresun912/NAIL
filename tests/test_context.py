"""Independent checks for the v8 initialization, optimizer, and paired controls."""

import unittest
from dataclasses import replace

import numpy as np
from scipy.special import expit, logit

import nail
from experiments.evidence import defaults, evaluate, verify
from experiments.sweep import evaluate_evidence
from experiments.transfer import score
from experiments.view_noise import permute_observed
from nail.data import split
from nail.model import initialize, support_design
from nail.refine import estimates, prepare_blocks, prepare_views
from nail.transfer import transfer_start


class ContextTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(812)
        self.x = [rng.random((74, d)) for d in (8, 7, 13, 155)]
        self.x[3][:, 1::3] = 0
        self.y = (rng.random((74, 45)) < 0.15).astype(float)
        self.cfg = nail.transfer_options(context=True, seed=1)

    def test_bounded_conditional_transfer(self):
        # Feature Gram equals x x'. Only the first three rows have targets.
        # On row 2 label 1 is the only missing label and has prior 0.5.
        x = np.array([-1.0, 1.0, 1.0, -1.0])
        weak = np.full((4, 17), np.nan)
        weak[0, 0] = 1
        weak[2, 0] = 0
        weak[1, 1:] = 0
        prep, _ = prepare_views([x[:, None]], np.ones((4, 1)), weak)
        for propagate in (True, False):
            for nonempty in (True, False):
                w = transfer_start(
                    prep,
                    weak,
                    0.5,
                    context=True,
                    propagate=propagate,
                    nonempty=nonempty,
                )
                rhs = np.array([0.5, 0.2 if propagate and nonempty else 0.0, -0.5, 0.0])
                f = x * (x @ rhs) / 3.5
                f[:3] = 2 * f[:3] - rhs[:3]
                lift = 6 * f / np.sqrt(0.28)
                expected = expit(lift - np.log(np.exp(lift.clip(-2, 2)).mean()))
                if nonempty:
                    expected[1] = min(0.9999, expected[1] / max(0.1, expected[1]))
                np.testing.assert_allclose(w[:, 0], expected, atol=1.0e-12)

    def test_gate_when_linear_estimate_is_floored(self):
        weak = np.zeros((10, 40))
        weak[:, 20:] = np.nan
        prep, _ = prepare_views([np.ones((10, 4))], np.ones((10, 1)), weak)
        w = transfer_start(prep, weak, context=True)
        e = 0.5 / 11
        np.testing.assert_allclose(w[:, :20], e - 0.75 * e**2)

    def test_histogram_and_projection_indices(self):
        ox = np.ones((len(self.y), 4), bool)
        ox[:12, 3] = False
        self.x[3][:12, 1::3] = np.nan
        data = prepare_blocks(self.x, ox, fourth_root=True, skip_empty=True)
        # Rebuild by supplying explicit square roots and retaining all bins.
        original = prepare_blocks(
            [
                np.sqrt(a.astype(np.float32 if a.shape[1] > 128 else float))
                for a in self.x
            ],
            ox,
        )
        for k, reference in zip(
            data.parts + data.views, original.parts + original.views
        ):
            np.testing.assert_allclose(k, reference, rtol=0, atol=1.0e-6)
        for bad in (0, 1, "True"):
            with self.assertRaises(ValueError):
                prepare_blocks(self.x, ox, skip_empty=bad)
            with self.assertRaises(ValueError):
                nail.transfer_options(context=bad)

    def test_support_derivative_and_iteration(self):
        t = split((self.x, self.y), 1)
        weak = t.weak
        prep, rel = prepare_views(t.raw, t.ox, weak, sharpen=True)
        w = transfer_start(prep, weak, context=True)
        cfg = replace(self.cfg, variant="bce", iterations=1)
        y, k, p = estimates(weak)[:3]
        q = k[k.any(1)].mean()
        v = min(1, 4 * (1 - q) ** 2)
        design = 1 - v * (0.25 + 16 * w)
        a, h = support_design(w, p, q, context=True)
        np.testing.assert_allclose(a, design)
        np.testing.assert_allclose(
            h, 1 + v * (3 / np.sqrt(np.maximum(p, 1 / 4096)) - 1)
        )
        for arr in support_design(w, p, 1.0, context=True):
            np.testing.assert_array_equal(arr, np.ones_like(arr))
        F, U, b = initialize(prep, weak, cfg, w, True)
        m = nail.optimize(
            prep, weak, cfg, w, reliability=rel, canonical=True, residual=1.0
        )
        inv = 1 / (p * (1 - p))
        direction = (
            2 / len(k) * np.sum((m.initial - y) * k * design, axis=0) * inv / inv.mean()
        )
        step = (
            m.trace[0, 2]
            * direction
            * min(1, 0.04 * q * np.sqrt(len(p)) / np.linalg.norm(direction))
        )
        offset = logit(0.02 + 0.96 * w) / 2.7 - (F @ U[-1] + b)
        np.testing.assert_allclose(m.offset, offset - (design - 1) * step, atol=1e-12)
        np.testing.assert_allclose(m.b + m.U[-1].sum(0), b - step, atol=1e-12)

    def test_modes_and_hidden_inputs(self):
        for c in (16, 17, 32, 33):
            t = split((self.x, self.y[:, :c]), 1)
            masked = [
                np.where(t.ox[:, v, None], x, np.nan) for v, x in enumerate(t.raw)
            ]
            weak = t.weak
            weak[:, -1] = np.nan
            shared = nail.fit_transfer(
                t.raw, weak, t.ox, self.cfg, nonempty=True, both_kernels=True
            )
            for key, m in shared.items():
                cfg = replace(self.cfg, kernel=key)
                other = nail.fit_transfer(
                    masked, 2 * weak - 1, t.ox, cfg, nonempty=True
                )
                np.testing.assert_array_equal(m.scores(), other.scores())
                self.assertTrue((m.trace[:, 1] <= m.trace[:, 0] + 1e-10).all())
                prev = nail.fit_transfer(
                    t.raw,
                    weak,
                    t.ox,
                    replace(cfg, context=False, support=True),
                    nonempty=True,
                )
                self.assertEqual(np.array_equal(prev.scores(), m.scores()), c <= 16)

    def test_crossed_controls_and_replay(self):
        self.assertEqual(defaults(context=True), (*range(1, 11), *range(1301, 1311)))
        t = split((self.x, self.y), 1)
        out = evaluate(t, 1, "synthetic", nail, context=True)
        verify(t, 1, "synthetic", out, replay=True, context=True)
        blocks = prepare_blocks(t.raw, t.ox)
        runs = {r["variant"]: r for r in evaluate_evidence(t, 1, blocks, context=True)}
        self.assertEqual(len(runs), 11)
        prep, rel = blocks.combine(t.weak, sharpen=True)
        for v, old_start, old_update in [
            ("v7", True, True),
            ("v7_start", True, False),
            ("v7_update", False, True),
            ("full", False, False),
        ]:
            cfg = nail.transfer_options(
                seed=1, support=old_update, context=not old_update, kernel="linear"
            )
            w = transfer_start(prep, t.weak, support=old_start, context=not old_start)
            model = nail.optimize(
                prep, t.weak, cfg, w, reliability=rel, residual=1.0, canonical=True
            )
            expected = score(t, model.scores(), t.hidden)
            for name, val in expected.items():
                self.assertAlmostEqual(runs[v][name], val)
        out["v8"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            verify(t, 1, "synthetic", out, context=True)

    def test_misalignment_uses_only_visible_descriptors(self):
        ox = np.array([[1], [0], [1], [1], [0], [1]], bool)
        x = np.arange(len(ox), dtype=float)[:, None]
        x[~ox] = np.nan
        original = x.copy()
        z = permute_observed([x], ox, 0, 1301)[0]
        np.testing.assert_array_equal(x, original)
        self.assertTrue(np.isnan(z[~ox]).all())
        self.assertTrue((z[ox] != x[ox]).all())
        np.testing.assert_array_equal(np.sort(z[ox]), np.sort(x[ox]))
        with self.assertRaises(ValueError):
            permute_observed([x], ox[:1], 0, 1301)
