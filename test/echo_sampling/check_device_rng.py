"""On-device Philox proposals for a native G2S server with CUDA ES."""
import os
import unittest

import numpy as np
from check_es import simulate


class EchoDeviceRng(unittest.TestCase):
    def compare(self, ti, di, *options, categorical=False, repeat=True, vary_seed=False):
        device = os.environ.get("G2S_TEST_CUDA_DEVICE", "0")
        hard = np.isfinite(di)

        def run(block, seed=731):
            result = simulate(ti, di, "-n", 17, "-k", 7.5, "-W_CUDA", device, "-es-cuda", block,
                              "-es-device-rng", *options, categorical=categorical, seed=seed,
                              jobs=1 if block == 32 else 4)
            values, sources = result["simulation"], result["indexmap"]
            self.assertEqual(values.shape, di.shape)
            self.assertEqual(sources.shape, di.shape)
            np.testing.assert_array_equal(values[hard], di[hard])
            self.assertTrue(np.all(sources[hard] == np.iinfo(np.uint32).max))
            self.assertTrue(np.all(sources[~hard] < ti.size))
            np.testing.assert_array_equal(values[~hard], ti.ravel()[sources[~hard]])
            return result

        baseline = run(32)
        for _ in range(2 if repeat else 1):
            other = run(128)
            for key in ("simulation", "indexmap"):
                np.testing.assert_array_equal(np.ascontiguousarray(baseline[key]).view(np.uint8),
                                              np.ascontiguousarray(other[key]).view(np.uint8))
        if vary_seed:
            self.assertFalse(np.array_equal(run(128, 732)["indexmap"], baseline["indexmap"]))
        return baseline

    def test_unconditional_image(self):
        y, x = np.indices((19, 23))
        ti = ((x * y + x + 3*y) % 4).astype(np.float32)
        self.compare(ti, np.full((11, 13), np.nan, np.float32), categorical=True)

    def test_conditioned_volume(self):
        ti = np.random.default_rng(42).standard_normal((11, 13, 15)).astype(np.float32)
        di = np.full((6, 8, 9), np.nan, np.float32)
        di.flat[::13] = 2.5
        self.compare(ti, di, "-R-adaptive", 11, "-adaptive-threshold", 0.125)

    def test_empty_events(self):
        # Orthogonal singleton axes make every informed lag infeasible. Only
        # the per-cell flat draw can change the output, independently of path.
        ti = np.arange(53, dtype=np.float32).reshape(53, 1)
        di = np.full((1, 21), np.nan, np.float32)
        baseline = self.compare(ti, di, vary_seed=True)
        self.assertGreater(np.unique(baseline["indexmap"]).size, 1)
        legacy = simulate(ti, di, "-n", 17, "-k", 7.5)
        self.assertFalse(np.array_equal(legacy["indexmap"], baseline["indexmap"]))

    def test_exhaustive_fallback(self):
        # All eight hard matches are in the first TI column. Moving left
        # rejects them all and forces a tied exhaustive search.
        ti = np.ones((17, 5), np.float32)
        ti[:, 0] = 0
        di = np.array([[np.nan, 0]], np.float32)
        result = self.compare(ti, di, categorical=True, repeat=False)
        self.assertLess(result["indexmap"][0, 0] % ti.shape[1], ti.shape[1] - 1)

    def test_invalid_flag(self):
        ti = np.ones((3, 5), np.float32)
        di = np.full((3, 5), np.nan, np.float32)
        with self.assertRaisesRegex(Exception, "requires -W_CUDA or -es-cuda"):
            simulate(ti, di, "-es-device-rng")
        with self.assertRaisesRegex(Exception, "flag without arguments"):
            simulate(ti, di, "-es-cuda", 32, "-es-device-rng", 1)


if __name__ == "__main__":
    unittest.main()
