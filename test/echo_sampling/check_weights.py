"""Weighted and penalized ES against a native G2S server with CUDA."""
import os
import unittest

import numpy as np
from check_es import simulate


class EchoWeights(unittest.TestCase):
    def compare(self, training, destination, categorical, *options, hard=True):
        rng = np.random.default_rng(8149)
        ti = rng.standard_normal(training).astype(np.float32)
        if categorical:
            ti = np.digitize(ti, [-0.5, 0.5]).astype(np.float32)
        di = np.full(destination, np.nan, np.float32)
        if hard:
            di.flat[[0, 1, di.size // 2, -1]] = [0, 1, 0, 7]
        fixed = np.isfinite(di)
        device = os.environ.get("G2S_TEST_CUDA_DEVICE", "0")
        args = ("-n", 17, "-k", 7.5, *options)
        cpu = simulate(ti, di, *args, categorical=categorical)
        for block in (32, 128):
            with self.subTest(block=block, shape=destination, categorical=categorical):
                gpu = simulate(ti, di, *args, "-W_CUDA", device, "-es-cuda", block,
                               "-wPO", jobs=4, categorical=categorical)
                for key in ("simulation", "indexmap"):
                    np.testing.assert_array_equal(gpu[key], cpu[key])
                values, sources = gpu["simulation"], gpu["indexmap"]
                np.testing.assert_array_equal(values[fixed], di[fixed])
                self.assertTrue(np.all(sources[fixed] == np.iinfo(np.uint32).max))
                np.testing.assert_array_equal(values[~fixed], ti.ravel()[sources[~fixed]])

    def test_kernel_and_decay(self):
        # Excluded offsets and an ignored center value. Unequal side
        # lengths and asymmetric weights expose indexing mistakes.
        kernel = np.arange(15, dtype=np.float32).reshape(3, 5)
        kernel[1, 2] = np.nan
        kernel[0, 1] = -1
        self.compare((19, 23), (8, 11), True, "-ki", kernel)
        self.compare((11, 13, 17), (6, 8, 9), False, "-alpha", 1.25, hard=False)

    def test_penalties(self):
        self.compare((17, 21), (11, 12), True, "-penalty", 0.875, hard=False)
        # Repeated changes include a zero-penalty bin and exercise the
        # informed fraction with fixed cells excluded from path ranks.
        curve = [0.125 * (i % 5) for i in range(64)]
        self.compare((9, 11, 13), (5, 6, 7), False, "-penalty", curve)

    def test_combined(self):
        kernel = np.arange(45, dtype=np.float32).reshape(3, 3, 5)
        kernel[1, 1, 2] = 0
        kernel[0, 0] = 0
        self.compare((9, 11, 13), (6, 7, 8), False, "-ki", kernel,
                     "-alpha", 0.75, "-penalty", 0.125,
                     "-R-adaptive", 13, "-adaptive-threshold", 0.125)
        self.compare((8, 11, 12), (5, 6, 7), True, "-ki", kernel, "-alpha", 1.5,
                     "-penalty", [0.05 * (i % 7) for i in range(64)])


if __name__ == "__main__":
    unittest.main()
