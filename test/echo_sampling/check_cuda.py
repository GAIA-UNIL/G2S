"""Run against a native G2S server with the optional ES CUDA plugin."""
import os
import unittest

import numpy as np
from check_es import simulate


class EchoCuda(unittest.TestCase):
    def test_seeded_outputs(self):
        device = os.environ.get("G2S_TEST_CUDA_DEVICE", "0")
        for categorical in (False, True):
            ti = np.random.default_rng(42).standard_normal((37, 45)).astype(np.float32)
            if categorical:
                ti = (ti > 0).astype(np.float32)
            di = np.full((53, 61), np.nan, np.float32)
            options = ("-n", 32 if categorical else 17, "-wPO")
            cpu = simulate(ti, di, *options, jobs=4, categorical=categorical)
            for args in (("-W_CUDA", device), ("-W_CUDA", 0, "-es-cuda", 32), ("-W_CUDA", device)):
                with self.subTest(category=categorical, args=args):
                    result = simulate(ti, di, *options, *args, jobs=4, categorical=categorical)
                    for key in ("simulation", "indexmap"):
                        np.testing.assert_array_equal(result[key], cpu[key])
                    np.testing.assert_array_equal(result["simulation"], ti.ravel()[result["indexmap"]])

    def test_explicit_cuda_errors(self):
        ti = np.arange(16*13, dtype=np.float32).reshape(16, 13)
        di = np.full((6, 9), np.nan, np.float32)
        with self.assertRaisesRegex(Exception, "unavailable ES CUDA device"):
            simulate(ti, di, "-W_CUDA", "invalid-device")
        with self.assertRaisesRegex(Exception, "32 or 128"):
            simulate(ti, di, "-es-cuda", 64)
        with self.assertRaisesRegex(Exception, "unconditional 2D"):
            simulate(ti, di, "-W_CUDA", 0, "-alpha", 1)
        di.flat[0] = ti.flat[0]
        with self.assertRaisesRegex(Exception, "unconditional 2D"):
            simulate(ti, di, "-W_CUDA", 0)


if __name__ == "__main__":
    unittest.main()
