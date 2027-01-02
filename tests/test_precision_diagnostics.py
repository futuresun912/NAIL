"""Tests for paired v12 precision, budget matching and split verification."""

import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import numpy as np

from experiments import precision_diagnostics as diag
from nail.data import Trial


class PrecisionDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        y = np.zeros((8, 4))
        y[:5, 1] = 1
        y[:6, 3] = 1
        y[6:, 0] = 1
        ids = np.arange(len(y))
        oy = np.broadcast_to(ids[:, None] < 6, y.shape)
        self.t = Trial([], y, np.ones((8, 6), bool), oy, ids < 7, ids)
        self.archive = {k: getattr(self.t, k) for k in diag.MASKS}
        self.archive.update(
            v11=np.tile([0.6, 0.5, 0.2, 0.8], (8, 1)),
            v12=np.tile([0.7, 0.7, 0.2, 0.3], (8, 1)),
        )

    def test_scope_ties_and_budget(self):
        rows = list(diag.evaluate("corel5k", 1, self.t, self.archive))
        self.assertEqual(len(rows), 8)
        hidden = {(r["scope"], r["model"]): r for r in rows if r["task"] == "hidden"}
        self.assertEqual(hidden["rare", "v11"]["predictions"], 1)
        rare = hidden["rare", "v12"]
        self.assertEqual(rare["entries"], 3)
        self.assertEqual(rare["budget"], 1)
        self.assertEqual(rare["predictions"], 2)
        self.assertEqual(rare["matched_predictions"], 0)
        self.assertEqual(rare["matched_fn"], 1)
        for k in ("win_fraction", "ap", "pooled_ap", "precision"):
            self.assertEqual(rare[k], 0.5)
        full = hidden["all", "v12"]
        self.assertEqual(full["budget"], 2)
        self.assertEqual(full["matched_predictions"], 2)
        self.assertEqual(full["matched_fn"], 0)
        self.assertEqual(full["win_fraction"], 2 / 3)

    def test_cohorts_sign_and_incomplete_pairs(self):
        for seeds in ((1, 2101), (2201, 2202)):
            rows = []
            for seed in seeds:
                archive = dict(self.archive)
                if seed == seeds[0]:
                    archive["v12"] = np.tile([0.7, 0.4, 0.2, 0.3], (8, 1))
                rows.extend(diag.evaluate("pascal07", seed, self.t, archive))
            self.assertEqual({r["scope"] for r in rows}, {"all"})
            fp = next(r for r in diag.paired(rows, seeds) if r["metric"] == "fp")
            self.assertEqual(fp["control"], "v11")
            self.assertEqual((fp["wins"], fp["ties"], fp["losses"]), (1, 1, 0))
            self.assertEqual(fp["delta"], -0.5)
            expected = (-0.5, -0.5) if seeds[0] == 1 else (-1, 0)
            self.assertEqual((fp["low"], fp["high"]), expected)
            for bad in (rows[:-1], rows + rows[:1]):
                with self.assertRaises(ValueError):
                    list(diag.paired(bad, seeds))

    def test_split_and_probability_checks(self):
        for key in diag.MASKS:
            bad = dict(self.archive)
            bad[key] = self.archive[key] + 1
            with self.assertRaises(AssertionError):
                list(diag.evaluate("corel5k", 1, self.t, bad))
        self.archive["v12"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            list(diag.evaluate("pascal07", 1, self.t, self.archive))

    def test_run_separates_masks_and_csv_outputs(self):
        root = Path("runs/precision")
        self.assertEqual(diag.SEEDS, (*range(1, 11), *range(2101, 2111)))
        self.assertEqual(diag.EXTRA, tuple(range(2201, 2211)))
        output = {}
        with (
            patch.multiple(
                diag,
                SEEDS=(1, 2101),
                EXTRA=(2201,),
                SIZES=dict.fromkeys(("corel5k", "pascal07"), self.t.y.shape),
            ),
            patch.object(diag, "loadmat", return_value={"label": self.t.y}) as load,
            patch.object(diag, "split", return_value=self.t),
            patch.object(diag, "independent_mask", return_value=self.t) as mask,
            patch.object(diag.np, "load", return_value=nullcontext(self.archive)),
            patch.object(diag, "write", side_effect=output.__setitem__),
        ):
            diag.run(root)
        self.assertEqual(load.call_args.kwargs, {"variable_names": ["label"]})
        self.assertEqual([call.args[1] for call in mask.call_args_list], [2201, 2201])
        for prefix, seeds in (("precision", {1, 2101}), ("independent", {2201})):
            trials = output[root / f"{prefix}_trials.csv"]
            pairs = output[root / f"{prefix}_pairs.csv"]
            self.assertEqual({r["seed"] for r in trials}, seeds)
            self.assertEqual({r["n"] for r in pairs}, {len(seeds)})
            self.assertEqual(len(trials), 12 * len(seeds))
            self.assertEqual(len(pairs), 6 * len(diag.FIELDS))


if __name__ == "__main__":
    unittest.main()
