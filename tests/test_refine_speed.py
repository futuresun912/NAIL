"""Check storage reuse against a dense ridge solve and a second mask."""

import unittest

import numpy as np

from nail.refine import feature_residual, prepare_blocks


class PackedRidgeTests(unittest.TestCase):
    def test_single_use_keeps_diagonal_and_cached_views(self):
        rng = np.random.default_rng(731)
        ox = rng.random((165, 4)) > 0.4
        ox[~ox.any(1), 1] = True
        xs = [rng.random((len(ox), d)) for d in (7, 11, 9, 5)]
        blocks = prepare_blocks(xs, ox)
        for step in (2, 3):
            weak = rng.choice([-1.0, 1.0, np.nan], size=(165, 39))
            weak[::step] = np.nan
            weak.setflags(write=False)
            dense, _ = blocks.combine(weak)
            for soft in (None, rng.normal(size=weak.shape)):
                if soft is not None:
                    soft.setflags(write=False)
                expected = feature_residual(dense, weak, imputed=soft)[0]
                packed, _ = blocks.combine(weak, _compact=True)
                for consume in (False, True):
                    got, _ = feature_residual(
                        packed, weak, imputed=soft, _consume=consume
                    )
                    np.testing.assert_array_equal(got, expected)
                    np.testing.assert_array_equal(
                        packed.similarity.diagonal(), dense.similarity.diagonal()
                    )
                self.assertIsNone(packed.similarity.train)
                self.assertIsNone(packed.similarity.holdout)
                with self.assertRaisesRegex(ValueError, "single-use"):
                    feature_residual(packed, weak)


if __name__ == "__main__":
    unittest.main()
