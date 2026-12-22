"""Replay checks against a running native G2S server with the ES CUDA plugin."""
import os
import unittest

import numpy as np
from check_es import simulate


class EchoDeterminism(unittest.TestCase):
    def assert_replay(self, result, expected):
        for key in ("simulation", "indexmap"):
            actual, baseline = result[key], expected[key]
            self.assertEqual(actual.shape, baseline.shape)
            self.assertEqual(actual.dtype, baseline.dtype)
            # Compare bits too, including the sign of zero in continuous fields.
            np.testing.assert_array_equal(np.ascontiguousarray(actual).view(np.uint8),
                                          np.ascontiguousarray(baseline).view(np.uint8),
                                          err_msg=key)

    def check_replay(self, training, destination, categorical):
        # A periodic pattern creates many tied candidates. The continuous
        # palette also includes zeros of both signs and adjacent float values.
        z, y, x = np.indices(training if len(training) == 3 else (1, *training))
        pattern = (x + 3*y + 5*z + x*y) % 7
        if categorical:
            palette = np.array([0, 0, 0, 1, 1, 1, 2], np.float32)
        else:
            palette = np.array([0., -0., 0.1, 1., 1. + 2.**-23, -np.pi, np.sqrt(2.)], np.float32)
        ti = palette[pattern].reshape(training)
        di = np.full(destination, np.nan, np.float32)
        device = os.environ.get("G2S_TEST_CUDA_DEVICE", "0")

        def run(jobs, block=None, optimize=False, seed=731):
            args = ["-n", 13, "-k", 7.5]
            if block is not None:
                args.extend(["-W_CUDA", device, "-es-cuda", block])
            if optimize:
                args.append("-wPO")
            return simulate(ti, di, *args, categorical=categorical, jobs=jobs, seed=seed)

        baseline = run(1)
        self.assertEqual(baseline["simulation"].shape, destination)
        self.assertEqual(baseline["indexmap"].shape, destination)
        self.assertTrue(np.all(baseline["indexmap"] < ti.size))
        np.testing.assert_array_equal(baseline["simulation"], ti.ravel()[baseline["indexmap"]])
        for jobs, block, optimize in ((4, None, False), (4, None, True),
                                      (1, 32, False), (4, 128, True), (4, 128, True)):
            with self.subTest(jobs=jobs, block=block, optimize=optimize):
                self.assert_replay(run(jobs, block, optimize), baseline)

        # A worker ignoring -s could otherwise pass every replay comparison.
        changed = run(1, seed=732)
        self.assertFalse(np.array_equal(changed["indexmap"], baseline["indexmap"]))
        self.assert_replay(run(4, 32, True, seed=732), changed)

    def test_seeded_replay(self):
        for training, destination in (((17, 19), (10, 15)), ((9, 11, 13), (6, 7, 9))):
            for categorical in (False, True):
                with self.subTest(training=training, categorical=categorical):
                    self.check_replay(training, destination, categorical)


if __name__ == "__main__":
    unittest.main()
