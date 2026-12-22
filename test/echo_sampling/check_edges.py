"""Lossless reverse-edge storage against a native G2S server with CUDA."""
import os
import unittest

import numpy as np
from check_es import simulate


class EchoEdges(unittest.TestCase):
    def test_reverse_edges(self):
        device = os.environ.get("G2S_TEST_CUDA_DEVICE", "0")
        # A thin image with exactly 256 offsets fits the single-byte format.
        thin = np.full((1, 257), np.nan, np.float32)
        # Both opposite corners are available to the first simulated cell.
        # At least one is beyond lag 255 even on the first step. With n=32,
        # ample short edges pay for the second row array.
        volume = np.full((11, 12, 13), np.nan, np.float32)
        volume.flat[[0, -1]] = [-2, 2]
        # With one neighbour per cell, the second row array would cost more
        # than the edge savings when any distant dependency is present.
        for shape, di, n, radius in (((1, 269), thin, 32, 128),
                                     ((21, 23, 25), volume, 32, 20),
                                     ((21, 23, 25), volume, 1, 20)):
            with self.subTest(shape=shape, n=n):
                ti = np.random.default_rng(42).standard_normal(shape).astype(np.float32)
                options = ("-n", n, "-rmax", radius, "-k", 7.5)
                cpu = simulate(ti, di, *options)
                gpu = simulate(ti, di, *options, "-W_CUDA", device, jobs=4)
                for key in ("simulation", "indexmap"):
                    np.testing.assert_array_equal(gpu[key], cpu[key])


if __name__ == "__main__":
    unittest.main()
