"""Observed-only cardinality adjustments and end-to-end transfer checks."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
from scipy.special import expit

import nail
from experiments import cardinality as run
from nail.data import split
from nail.refine import (
    _association,
    _centered_rbf,
    _composed_rbf,
    estimates,
    feature_residual,
    prepare_blocks,
)
from nail.transfer import _cardinality_shift


def wide_reference(z, weak):
    """Count strictly higher missing logits directly, including boundary ties."""
    known = ~np.isnan(weak)
    support = (weak > 0).sum(0)
    budget = max(1, weak.shape[1] * int(support.sum()) // int(known.sum()))
    out = np.zeros_like(z)
    for i, j in zip(*np.where(~known)):
        rank = np.count_nonzero(weak[i] > 0)
        rank += np.count_nonzero(z[i, ~known[i]] > z[i, j])
        if rank < budget:
            out[i, j] = 0.25 if 1 <= support[j] <= 5 else 0.1
        elif rank > budget:
            out[i, j] = -0.5
    return out


def trial(labels):
    rng = np.random.default_rng(371)
    x = [rng.random((62, d)) for d in (8, 11, 135)]
    y = (rng.random((62, labels)) < np.linspace(0.05, 0.55, labels)).astype(float)
    return split((x, y), seed=202)


class CardinalityTests(unittest.TestCase):
    def test_wide_support_and_budget_ties(self):
        weak = np.zeros((14, 33))
        weak[:6, 0] = 1
        weak[:5, 1] = 1
        weak[0, 2] = 1
        weak[:2, 5:9] = 1
        weak[10:] = np.nan
        weak[11, -1] = 1
        weak[12, -2:] = 1
        weak[13, -3:] = 1
        # The budget is two. Observed logits must never compete for slots.
        z = np.where(np.isnan(weak), -1.0, 100.0)
        z[10:, :5] = [0.9, 0.9, 0.3, 0.3, -0.1]
        z[11, :5] = [0.2, -0.2, 0.8, 0.8, -0.1]
        weak.flags.writeable = z.flags.writeable = False
        expected = wide_reference(z, weak)
        np.testing.assert_array_equal(expected[10, :5], [0.1, 0.25, 0, 0, -0.5])
        np.testing.assert_array_equal(expected[11, 2:4], [0.25, 0.1])
        for nonempty in (False, True):
            np.testing.assert_array_equal(
                _cardinality_shift(z, weak, nonempty), expected
            )

    def test_budget_extremes(self):
        z = np.arange(3 * 34, dtype=float).reshape(3, 34)
        for value in (0.0, 1.0):
            weak = np.full_like(z, value)
            weak[0] = np.nan
            weak[1, -1] = np.nan
            np.testing.assert_array_equal(
                _cardinality_shift(z, weak, False), wide_reference(z, weak)
            )

    def test_medium_feedback_and_nonempty_gate(self):
        for c in (17, 32):
            weak = trial(c).weak
            known = np.isfinite(weak)
            z = np.random.default_rng(c).normal(size=weak.shape)
            terms = estimates(weak)
            delta, _ = _association(terms, 5.0, 0.0)
            evidence = np.where(known, 0, expit(2.7 * z) - terms[2])
            expected = 0.2 * (evidence @ delta) * np.clip(1 + 2 * z, 0, 1)
            expected[known] = 0
            self.assertGreater(np.max(np.abs(expected)), 1e-4)
            changed = np.where(known, 50.0, z)
            weak.flags.writeable = z.flags.writeable = False
            for logits in (z, changed):
                np.testing.assert_allclose(
                    _cardinality_shift(logits, weak, True), expected, atol=1e-12
                )
            np.testing.assert_array_equal(_cardinality_shift(z, weak, False), 0)
            np.testing.assert_array_equal(
                _cardinality_shift(z[:, :16], weak[:, :16], True), 0
            )

    def test_cached_upgrade_validates_inputs(self):
        weak = trial(20).weak
        scores = np.full_like(weak, 0.5)
        for value in (0, 1, -1, np.inf, np.nan):
            bad = scores.copy()
            bad[0, 0] = value
            with self.assertRaises(ValueError):
                nail.cardinality_scores(bad, weak)
        with self.assertRaises(ValueError):
            nail.cardinality_scores(scores[1:], weak)
        with self.assertRaises(ValueError):
            nail.cardinality_scores(scores, np.full_like(weak, np.nan))
        with self.assertRaises(TypeError):
            nail.cardinality_scores(scores, weak, nonempty=1)
        unchanged = nail.cardinality_scores(scores, weak)
        self.assertFalse(np.shares_memory(unchanged, scores))
        np.testing.assert_array_equal(unchanged, scores)

    def test_options_and_unsupported_comparisons(self):
        self.assertFalse(nail.transfer_options().cardinality)
        for invalid in (1, "yes", None):
            with self.assertRaises(ValueError):
                nail.transfer_options(cardinality=invalid)
        for mode in ("paper", "bias"):
            with self.assertRaises(ValueError):
                nail.Options(mode=mode, cardinality=True)
        t = trial(33)
        cfg = nail.transfer_options(cardinality=True)
        cache = nail.prepare_transfer(t.raw, t.ox, 33, cfg)
        for key in ("compare_precision", "compare_recall"):
            with self.assertRaises(ValueError):
                nail.fit_transfer(t.raw, t.weak, t.ox, cfg, **{key: True})
            with self.assertRaises(ValueError):
                cache.fit(t.weak, **{key: True})

    def test_masked_fits_cache_and_kernels(self):
        cfg = nail.transfer_options(cardinality=True)
        for c, nonempty in ((16, True), (20, False), (20, True), (40, False)):
            t = trial(c)
            masked = [
                np.where(t.ox[:, j, None], x, np.nan) for j, x in enumerate(t.raw)
            ]
            cache = nail.prepare_transfer(masked, t.ox, c, cfg)
            options = {"nonempty": nonempty, "both_kernels": True}
            joint = nail.fit_transfer(masked, t.weak, t.ox, cfg, **options)
            prepared = cache.fit(2 * t.weak - 1, **options)
            for kernel in ("gaussian", "linear"):
                with self.subTest(labels=c, nonempty=nonempty, kernel=kernel):
                    args = t.raw, t.weak, t.ox
                    base = nail.transfer_options(precision=True, kernel=kernel)
                    opt = nail.transfer_options(cardinality=True, kernel=kernel)
                    baseline = nail.fit_transfer(*args, base, nonempty=nonempty)
                    single = nail.fit_transfer(*args, opt, nonempty=nonempty)
                    z = baseline.F @ baseline.U[-1] + baseline.b
                    if baseline.offset is not None:
                        z += baseline.offset
                    prev = baseline.scores()
                    prev.flags.writeable = False
                    cached = nail.cardinality_scores(prev, t.weak, nonempty=nonempty)
                    np.testing.assert_array_equal(cached[t.oy], prev[t.oy])
                    np.testing.assert_allclose(
                        cached, single.scores(), rtol=1e-8, atol=1e-10
                    )
                    delta = _cardinality_shift(z, t.weak, nonempty)
                    np.testing.assert_array_equal(delta[t.oy], 0)
                    self.assertEqual(
                        bool(np.any(delta)), c > 32 or (c > 16 and nonempty)
                    )
                    for model in (single, joint[kernel], prepared[kernel]):
                        np.testing.assert_allclose(
                            model.scores(), expit(z + delta), rtol=1e-8, atol=1e-8
                        )


class FastKernelTests(unittest.TestCase):
    def test_fused_matches_centered_composition(self):
        rng = np.random.default_rng(952)
        for dtype in (np.float32, np.float64):
            for n, d in ((1, 9), (33, 6), (153, 173)):
                x = rng.normal(size=(n, d)).astype(dtype)
                for a in (x, x * 1e-6, np.ones_like(x)):
                    reference = _composed_rbf(_centered_rbf(a))
                    np.testing.assert_allclose(
                        _centered_rbf(a, compose=True),
                        reference,
                        atol=1e-10,
                        rtol=1e-10,
                    )

    def test_compact_factor_uses_only_upper_and_all_holdouts(self):
        rng = np.random.default_rng(35)
        n = 371
        x = [rng.random((n, c)) for c in (10, 25, 36)]
        t = split((x, rng.random((n, 23)) > 0.86), 48, r=0.35)
        cache = prepare_blocks(t.raw, t.ox)
        full, _ = cache.combine(t.weak, _compact=True)
        half, _ = cache.combine(t.weak, _compact=True, _upper=True)
        k, q = full.similarity, half.similarity
        self.assertGreater(len(k.train), 128)
        np.testing.assert_array_equal(k.diagonal(), q.diagonal())
        np.testing.assert_array_equal(k.holdout, q.holdout)
        np.testing.assert_array_equal(np.triu(k.train), np.triu(q.train))
        # Poison the unreferenced triangle so any accidental read is visible.
        q.train[np.tril_indices(len(q.train), -1)] = np.nan
        a = feature_residual(full, t.weak, _consume=True)[0]
        b = feature_residual(half, t.weak, _consume=True)[0]
        np.testing.assert_allclose(a, b, atol=1e-12)


class CardinalityExperimentTests(unittest.TestCase):
    def test_archive_and_invalid_timing(self):
        t = trial(33)
        for seed in (1, run.EXTRA[1]):
            record, timing = run.fit(t, "corel5k", seed)
            self.assertEqual(
                len(list(run.verify(t, "corel5k", seed, record))), 8 if seed == 1 else 4
            )
            run.check_times([timing], "corel5k", [seed])
            for changes in (
                {"speedup": 0},
                {"v12_cpu": np.nan},
                {"first": "unknown"},
                {"kernels": 9},
            ):
                with self.assertRaises(ValueError):
                    run.check_times([timing | changes], "corel5k", [seed])
            with self.assertRaises(ValueError):
                run.check_times([], "corel5k", [seed])
            bad = record.copy()
            bad["v13"] = record["v13"].copy()
            bad["v13"][t.oy] = 1.0
            with self.assertRaises(AssertionError):
                list(run.verify(t, "corel5k", seed, bad))
            if seed == 1:
                bad["v12_linear_trace"] = record["v12_linear_trace"] + 1
                with self.assertRaises(AssertionError):
                    run.compare_previous(record, bad)

    def test_rescore_csv_and_paired_versions(self):
        t = trial(20)
        with (
            TemporaryDirectory() as tmp,
            patch.object(run, "load", return_value=None),
            patch.object(run, "split", return_value=t),
            patch.multiple(run, MAIN=(1,), FRESH=(2301,), EXTRA=(2401,)),
        ):
            path = Path(tmp)
            with self.assertRaises(ValueError):
                run.run("pascal07", path, refit=True)
            run.run("pascal07", path)
            run.run("pascal07", path, audit=True, refit=True, previous=path)
            for group, n in (("standard", 2), ("independent", 1)):
                rows = run.read(path / f"pascal07_{group}_pairs.csv")
                self.assertEqual({r["control"] for r in rows}, {"v12"})
                self.assertEqual({int(r["n"]) for r in rows}, {n})
            path.joinpath("pascal07_trials.csv").write_text("wrong\n")
            with self.assertRaises(ValueError):
                run.run("pascal07", path, audit=True)


if __name__ == "__main__":
    unittest.main()
