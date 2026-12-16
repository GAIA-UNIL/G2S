"""Run against a native G2S server with the optional ES CUDA plugin."""
import os
import unittest

import numpy as np
from check_es import simulate


class EchoCuda(unittest.TestCase):
    def compare_seeded(self, training, destination):
        device = os.environ.get("G2S_TEST_CUDA_DEVICE", "0")
        for categorical in (False, True):
            ti = np.random.default_rng(42).standard_normal(training).astype(np.float32)
            if categorical:
                ti = np.digitize(ti, [-0.5, 0.5]).astype(np.float32)
            di = np.full(destination, np.nan, np.float32)
            options = ("-n", 32 if categorical else 17, "-wPO")
            cpu = simulate(ti, di, *options, jobs=4, categorical=categorical)
            for args in (("-W_CUDA", device), ("-W_CUDA", 0, "-es-cuda", 32), ("-W_CUDA", device)):
                with self.subTest(category=categorical, args=args):
                    result = simulate(ti, di, *options, *args, jobs=4, categorical=categorical)
                    for key in ("simulation", "indexmap"):
                        np.testing.assert_array_equal(result[key], cpu[key])
                    np.testing.assert_array_equal(result["simulation"], ti.ravel()[result["indexmap"]])

    def test_seeded_images(self):
        self.compare_seeded((37, 45), (53, 61))

    def test_seeded_volumes(self):
        # Distinct extents in z, y and x expose transposed or reused strides.
        self.compare_seeded((13, 17, 19), (9, 15, 11))

    def test_volume_boundaries(self):
        # Exercise pure vertical propagation, infeasible support, a volume
        # with only one destination slice and the no-neighbor case.
        for training, destination in (((13, 1, 1), (21, 1, 1)),
                                      ((2, 3, 4), (7, 5, 6)),
                                      ((7, 11, 12), (1, 8, 5)),
                                      ((1, 1, 1), (4, 3, 2))):
            with self.subTest(training=training, destination=destination):
                ti = np.arange(np.prod(training), dtype=np.float32).reshape(training)
                di = np.full(destination, np.nan, np.float32)
                cpu = simulate(ti, di, "-n", 32, "-k", 7.5)
                gpu = simulate(ti, di, "-n", 32, "-k", 7.5, "-W_CUDA", 0)
                for key in ("simulation", "indexmap"):
                    np.testing.assert_array_equal(gpu[key], cpu[key])

    def test_unsupported_rank(self):
        for shape in ((13,), (3, 4, 5, 6)):
            ti = np.ones(shape, np.float32)
            with self.subTest(shape=shape), self.assertRaisesRegex(Exception, "2D or 3D"):
                simulate(ti, np.full_like(ti, np.nan), "-W_CUDA", 0)

    def test_explicit_cuda_errors(self):
        ti = np.arange(16*13, dtype=np.float32).reshape(16, 13)
        di = np.full((6, 9), np.nan, np.float32)
        with self.assertRaisesRegex(Exception, "unavailable ES CUDA device"):
            simulate(ti, di, "-W_CUDA", "invalid-device")
        with self.assertRaisesRegex(Exception, "32 or 128"):
            simulate(ti, di, "-es-cuda", 64)
        with self.assertRaisesRegex(Exception, "CUDA ES requires a random path"):
            simulate(ti, di, "-W_CUDA", 0, "-R-val", 1)
        with self.assertRaisesRegex(Exception, "CUDA ES requires a random path"):
            simulate(ti, di, "-W_CUDA", 0, "-M", 4)


if __name__ == "__main__":
    unittest.main()
