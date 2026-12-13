"""Conditioned ES parity checks for a native G2S server with CUDA enabled."""
import os
import unittest

import numpy as np
from check_es import simulate


class EchoCudaConditioning(unittest.TestCase):
    def compare(self, ti, di, n, categorical):
        device = os.environ.get("G2S_TEST_CUDA_DEVICE", "0")
        options = ("-n", n, "-k", 7.5, "-wPO")
        hard = np.isfinite(di)
        reference = simulate(ti, di, *options, categorical=categorical)
        for block in (32, 128):
            with self.subTest(block=block):
                result = simulate(ti, di, *options, "-W_CUDA", device, "-es-cuda", block,
                                  jobs=4, categorical=categorical)
                values, sources = result["simulation"], result["indexmap"]
                np.testing.assert_array_equal(values[hard], di[hard])
                self.assertTrue(np.all(sources[hard] == np.iinfo(np.uint32).max))
                self.assertTrue(np.all(sources[~hard] < ti.size))
                np.testing.assert_array_equal(values[~hard], ti.ravel()[sources[~hard]])
                for key in ("simulation", "indexmap"):
                    np.testing.assert_array_equal(result[key], reference[key])

    def test_sparse(self):
        for training, destination, categorical in (((39, 43), (9, 13), True),
                                                   ((13, 17, 19), (7, 8, 11), False)):
            with self.subTest(training=training):
                ti = np.random.default_rng(42).standard_normal(training).astype(np.float32)
                if categorical:
                    ti = np.digitize(ti, [-0.5, 0.5]).astype(np.float32)
                di = np.full(destination, np.nan, np.float32)
                # Adjacent and distant observations, including an off-TI value.
                di.flat[[0, 1, di.size // 2, -1]] = [ti.flat[5], ti.flat[6], ti.flat[11], 9]
                self.compare(ti, di, 17, categorical)

    def test_dense(self):
        for training, destination, categorical in (((11, 13), (8, 9), False),
                                                   ((7, 8, 9), (5, 6, 8), True)):
            with self.subTest(training=training):
                ti = np.random.default_rng(73).standard_normal(training).astype(np.float32)
                if categorical:
                    ti = (ti > 0).astype(np.float32)
                di = np.resize(ti, destination)
                di.flat[::5] = np.nan
                self.compare(ti, di, 32, categorical)

    def test_thin_training_volumes(self):
        # The first infeasible lag truncates the event, even when later lags fit.
        for shape in ((4, 1, 1), (1, 1, 1)):
            with self.subTest(training=shape):
                ti = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
                di = np.full((8, 1, 1), np.nan, np.float32)
                di.flat[[0, 1, 4, 7]] = [0, 1, 3, 2]
                self.compare(ti, di, 32, False)

    def test_center_only(self):
        # All eight exact matches land on the same thread for both block sizes.
        # Only one unknown cell supplies a path seed, and n=1 includes the center.
        ti = np.ones((8, 128), np.float32)
        ti[:, 0] = 0
        di = np.array([[0, np.nan]], np.float32)
        self.compare(ti, di, 1, True)

    def test_fully_conditioned(self):
        # The worker should bypass the CUDA plugin when the path is empty.
        ti = np.arange(15, dtype=np.float32).reshape(3, 5)
        di = ti + 0.25
        result = simulate(ti, di, "-W_CUDA", os.environ.get("G2S_TEST_CUDA_DEVICE", "0"))
        np.testing.assert_array_equal(result["simulation"], di)
        self.assertTrue(np.all(result["indexmap"] == np.iinfo(np.uint32).max))


if __name__ == "__main__":
    unittest.main()
