"""Opt-in ES candidate injection against a native G2S server with CUDA."""
import os
import unittest

import numpy as np
from check_es import simulate


class EchoAdaptive(unittest.TestCase):
    def compare(self, ti, di, categorical):
        device = os.environ.get("G2S_TEST_CUDA_DEVICE", "0")

        def run(*options, block=None):
            cuda = () if block is None else ("-W_CUDA", device, "-es-cuda", block)
            return simulate(ti, di, "-n", 17, "-k", 7.5, *options, *cuda,
                            jobs=1 if block is None else 4, categorical=categorical)

        normal = run()
        active = run("-R-adaptive", 32)
        self.assertFalse(np.array_equal(normal["indexmap"], active["indexmap"]))
        high = 1 if categorical else 1e5
        for result in (run("-R-adaptive", 0), run("-R-adaptive", 32, "-adaptive-threshold", high),
                       run("-R-adaptive", 32, "-adaptive-threshold", high, block=32),
                       run("-R-adaptive", 32, "-adaptive-threshold", high, block=128)):
            for key in ("simulation", "indexmap"):
                np.testing.assert_array_equal(result[key], normal[key])
        hard = np.isfinite(di)
        for block in (32, 128):
            result = run("-R-adaptive", 32, "-adaptive-threshold", 0, block=block)
            for key in ("simulation", "indexmap"):
                np.testing.assert_array_equal(result[key], active[key])
            values, sources = result["simulation"], result["indexmap"]
            np.testing.assert_array_equal(values[hard], di[hard])
            self.assertTrue(np.all(sources[hard] == np.iinfo(np.uint32).max))
            np.testing.assert_array_equal(values[~hard], ti.ravel()[sources[~hard]])

    def test_poor_matches(self):
        for training, destination, categorical in (((29, 31), (11, 12), True),
                                                   ((9, 11, 13), (6, 7, 9), False)):
            with self.subTest(training=training):
                ti = np.random.default_rng(42).standard_normal(training).astype(np.float32)
                if categorical:
                    ti = np.digitize(ti, [-0.5, 0.5]).astype(np.float32)
                di = np.full(destination, np.nan, np.float32)
                di.flat[::13] = 9  # Out-of-training-image observations force poor matches.
                self.compare(ti, di, categorical)

    def test_invalid_settings(self):
        ti = np.arange(30, dtype=np.float32).reshape(5, 6)
        di = np.full((3, 4), np.nan, np.float32)
        for options in (("-R-adaptive", 33), ("-adaptive-threshold", 1),
                        ("-R-adaptive", 2, "-adaptive-threshold", "invalid")):
            with self.subTest(options=options), self.assertRaisesRegex(Exception, "adaptive"):
                simulate(ti, di, *options)


if __name__ == "__main__":
    unittest.main()
