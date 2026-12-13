"""Bounded adaptive ES against a native G2S server with CUDA."""
import os
import unittest

import numpy as np
from check_es import simulate


class EchoAdaptiveBatches(unittest.TestCase):
    def compare(self, ti, di, categorical, threshold, *extra, unchanged=False):
        device = os.environ.get("G2S_TEST_CUDA_DEVICE", "0")
        ordinary = ("-n", 8, "-k", 7.5, *extra)
        options = (*ordinary, "-R-adaptive", 13, "-adaptive-batch", 5,
                   "-adaptive-threshold", threshold)
        cpu = simulate(ti, di, *options, categorical=categorical)
        if unchanged:
            baseline = simulate(ti, di, *ordinary, categorical=categorical)
            for key in ("simulation", "indexmap"):
                np.testing.assert_array_equal(cpu[key], baseline[key])
        fixed = np.isfinite(di)
        for block in (32, 128):
            with self.subTest(block=block, categorical=categorical, threshold=threshold):
                gpu = simulate(ti, di, *options, "-W_CUDA", device, "-es-cuda", block,
                               "-wPO", jobs=4, categorical=categorical)
                for key in ("simulation", "indexmap"):
                    np.testing.assert_array_equal(gpu[key], cpu[key])
                values, sources = gpu["simulation"], gpu["indexmap"]
                np.testing.assert_array_equal(values[fixed], di[fixed])
                self.assertTrue(np.all(sources[fixed] == np.iinfo(np.uint32).max))
                self.assertTrue(np.all(sources[~fixed] < ti.size))
                np.testing.assert_array_equal(values[~fixed], ti.ravel()[sources[~fixed]])

    def test_irreducible_error(self):
        # The unknown cell sees absent classes on both sides of a mask-word
        # boundary. For continuous data both endpoints of the TI range are 0.
        ti = np.zeros((1, 129), np.float32)
        di = np.full((1, 67), 9, np.float32)
        di[:, ::2] = -9
        di[0, 33] = np.nan
        for categorical in (True, False):
            self.compare(ti, di, categorical, 0, unchanged=True)

    def test_threshold_equality_and_partial_last_batch(self):
        # Both classes exist, but every TI center has equal left and right
        # neighbors. A score of 1/2 is unavoidable and the lower bound is 0.
        ti = (np.arange(129, dtype=np.float32) % 2)[None, :]
        di = np.array([[0, np.nan, 1]], np.float32)
        self.compare(ti, di, True, 0.5, unchanged=True)
        self.compare(ti, di, True, 0.25)  # Three batches of 5, 5 and 3.

    def test_unconditional_and_weighted(self):
        rng = np.random.default_rng(42)
        ti = rng.integers(8, size=(29, 31)).astype(np.float32)
        self.compare(ti, np.full((21, 22), np.nan, np.float32), True, 0.375)

        ti = rng.standard_normal((11, 13, 17)).astype(np.float32)
        di = np.full((6, 7, 9), np.nan, np.float32)
        di.flat[::13] = 9
        kernel = np.arange(1, 28, dtype=np.float32).reshape(3, 3, 3)
        self.compare(ti, di, False, 0.5, "-ki", kernel, "-penalty", 0.125)

    def test_invalid_budget(self):
        ti = np.ones((5, 7), np.float32)
        di = np.full((3, 4), np.nan, np.float32)
        for options in (("-adaptive-batch", 1), ("-R-adaptive", 3, "-adaptive-batch", 0),
                        ("-R-adaptive", 3, "-adaptive-batch", 4)):
            with self.subTest(options=options), self.assertRaisesRegex(Exception, "adaptive"):
                simulate(ti, di, *options)


if __name__ == "__main__":
    unittest.main()
