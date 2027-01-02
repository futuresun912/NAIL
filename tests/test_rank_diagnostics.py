"""Small verified splits for the v11 ranking and call-budget analysis."""

import unittest

import numpy as np

from experiments.rank_diagnostics import MASKS, evaluate, paired, pooled_ap
from nail.data import Trial


class RankDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        y = np.zeros((9, 4))
        y[:5, 2] = 1
        y[:6, 3] = 1
        y[6:8, 0] = 1
        ids = np.arange(len(y))
        oy = np.broadcast_to(ids[:, None] < 6, y.shape)
        self.t = Trial([], y, np.ones((9, 1), bool), oy, ids < 7, ids)
        self.archive = {k: getattr(self.t, k) for k in MASKS}
        self.archive.update(
            v9=np.full_like(y, 0.5),
            v10=np.tile([0.55, 0.2, 0.1, 0.6], (9, 1)),
            v11=np.zeros_like(y),
        )
        self.archive["v11"][6:] = [
            [0.7, 0.7, 0.2, 0.95],
            [0.8, 0.7, 0.1, 0.9],
            [0.9, 0.1, 0.2, 0.5],
        ]

    def test_pooled_ap_ties(self):
        y = np.array([True, False, True, False])
        scores = np.array([0.9, 0.8, 0.8, 0.3])
        for i in ([0, 1, 2, 3], [3, 2, 1, 0]):
            self.assertAlmostEqual(pooled_ap(y[i], scores[i]), (1 + 2 / 3) / 2)

    def test_scope_and_budget(self):
        rows = {
            (r["task"], r["scope"], r["model"]): r
            for r in evaluate("corel5k", 1, self.t, self.archive)
        }
        self.assertEqual(len(rows), 12)
        rare = rows["hidden", "rare", "v11"]
        self.assertEqual(rare["entries"], 3)
        self.assertEqual(rare["predictions"], 2)
        self.assertEqual(rare["budget"], 1)
        self.assertEqual(rare["matched_predictions"], 0)
        self.assertEqual(rare["ap"], 0.5)
        self.assertEqual(rare["win_fraction"], 0.5)
        full = rows["hidden", "all", "v11"]
        self.assertEqual(full["budget"], 2)
        self.assertEqual(full["matched_predictions"], 1)
        self.assertEqual(full["win_fraction"], 1 / 3)
        self.assertEqual(rows["hidden", "all", "v9"]["predictions"], 0)
        # The all-negative holdout row affects pooled AP but not rowwise AP.
        test = rows["holdout", "rare", "v11"]
        self.assertEqual(test["ap"], 1)
        self.assertEqual(test["pooled_ap"], 0.5)
        for row in rows.values():
            if row["model"] == "v10":
                self.assertEqual(row["budget"], row["matched_predictions"])
                self.assertEqual(row["hs"], row["matched_hs"])

    def test_paired_errors_and_strata(self):
        seeds = (1, 1901)
        rows = [r for s in seeds for r in evaluate("pascal07", s, self.t, self.archive)]
        self.assertEqual({r["scope"] for r in rows}, {"all"})
        for r in rows:
            if r["seed"] == 1901 and r["model"] == "v11":
                r["fn"] = 1
        result = next(
            r
            for r in paired(rows, seeds)
            if r["control"] == "v9" and r["task"] == "hidden" and r["metric"] == "fn"
        )
        self.assertEqual(result["wins"], 1)
        self.assertEqual(result["ties"], 1)
        for key in ("delta", "low", "high"):
            self.assertEqual(result[key], -0.5)
        with self.assertRaises(ValueError):
            list(paired(rows + rows[:1], seeds))

    def test_wrong_split_or_scores(self):
        with self.assertRaises(AssertionError):
            list(
                evaluate(
                    "pascal07", 1, self.t, dict(self.archive, ids=self.t.ids[::-1])
                )
            )
        self.archive["v11"][0, 0] = np.nan
        with self.assertRaises(ValueError):
            list(evaluate("pascal07", 1, self.t, self.archive))


if __name__ == "__main__":
    unittest.main()
