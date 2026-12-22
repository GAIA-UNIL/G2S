"""Regression cases for native ES exhaustive searches with CUDA pruning."""
import os
import unittest

import numpy as np
from check_es import simulate


class EchoPruning(unittest.TestCase):
    def compare(self, ti, di, categorical, *options):
        # Even the smallest feasible box in these fixtures has more than
        # 8 * 128 centers. Each lane can fill its local top eight and prune.
        args = ("-k", 7.5, *options)
        cpu = simulate(ti, di, *args, categorical=categorical)
        device = os.environ.get("G2S_TEST_CUDA_DEVICE", "0")
        fixed = np.isfinite(di)
        for block in (32, 128):
            with self.subTest(block=block):
                gpu = simulate(ti, di, *args, "-W_CUDA", device, "-es-cuda", block,
                               jobs=4, categorical=categorical)
                for key in ("simulation", "indexmap"):
                    np.testing.assert_array_equal(gpu[key], cpu[key])
                values, sources = gpu["simulation"], gpu["indexmap"]
                np.testing.assert_array_equal(values[fixed], di[fixed])
                self.assertTrue(np.all(sources[fixed] == np.iinfo(np.uint32).max))
                np.testing.assert_array_equal(values[~fixed], ti.ravel()[sources[~fixed]])

    def test_equal_scores(self):
        # Many exact ties occur after each lane's local list is full.
        ti = (np.indices((71, 83))[1] % 3).astype(np.float32)
        di = ti[:7, :11].copy()
        di[:, 2::3] = np.nan
        self.compare(ti, di, True, "-n", 32)

    def test_weighted_volume(self):
        rng = np.random.default_rng(8149)
        ti = rng.standard_normal((15, 17, 19)).astype(np.float32)
        di = rng.standard_normal((5, 6, 7)).astype(np.float32)
        di.flat[::6] = np.nan
        kernel = np.arange(1, 46, dtype=np.float32).reshape(3, 3, 5)
        self.compare(ti, di, False, "-n", 32, "-ki", kernel, "-penalty", 0.125)

    def test_exhaustive_fallback(self):
        # All hard lists contain only rightmost-column centers. No shift
        # to the first simulated cell can fit, forcing a tied fallback.
        ti = np.ones((53, 67), np.float32)
        ti[:, -1] = 0
        di = np.zeros((9, 2), np.float32)
        di[:, 1] = np.nan
        self.compare(ti, di, True, "-n", 9, "-rmax", 9)


if __name__ == "__main__":
    unittest.main()
