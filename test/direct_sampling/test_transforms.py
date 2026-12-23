"""Run with Python against a G2S server with the native ds worker."""
import unittest

import numpy as np
from g2s import g2s


class DirectSamplingTransforms(unittest.TestCase):
    def fill_center(self, di, kernel, *options):
        # Alternating horizontal rows in 2D and horizontal planes in 3D.
        ti = (np.indices((8,) * di.ndim)[0] % 2).astype(np.float32)
        result = g2s("-a", "ds", "-ti", ti, "-di", di, "-dt", [1],
                     "-ki", kernel, "-n", 4, "-th", 0, "-f", 1,
                     "-s", 1927, "-j", 1, *options)
        observed = np.isfinite(di)
        simulation = result["simulation"]
        np.testing.assert_array_equal(simulation[observed], di[observed])
        return simulation[~observed].item()

    def test_quarter_turn(self):
        for rank in (2, 3):
            # Only the centre is missing. The four known neighbours form
            # a vertical stripe, so the exact match changes after a turn.
            di = (np.indices((3,) * rank)[-1] % 2).astype(np.float32)
            center = (1,) * rank
            di[center] = np.nan
            kernel = np.full_like(di, np.nan)
            for side in (0, 2):
                kernel[center[:-1] + (side,)] = 1
                kernel[(side,) + center[1:]] = 1
            if rank == 2:
                turn = np.full_like(di, np.pi / 2)
            else:
                # Rotate x onto z about the y axis.
                turn = np.zeros(di.shape + (4,), dtype=np.float32)
                turn[...] = [0, -np.sqrt(0.5), 0, np.sqrt(0.5)]
            for mode in ([], ["-fs"]):
                with self.subTest(rank=rank, mode=mode):
                    self.assertEqual(self.fill_center(di, kernel, *mode), 0)
                    self.assertEqual(self.fill_center(di, kernel, *mode, "-rmi", turn), 1)

    def test_scale_changes_lookup_only(self):
        # The TI neighbour one row away always has the opposite value.
        # A scale of two reads the observation two rows away in the DI.
        di = np.zeros((5, 5), dtype=np.float32)
        di[2, :] = 1  # Neither possible centre value is an isolated cell.
        di[2, 2] = np.nan
        di[4, 2] = 1
        kernel = np.full((3, 3), np.nan, dtype=np.float32)
        kernel[2, 1] = 1
        self.assertEqual(self.fill_center(di, kernel), 1)
        self.assertEqual(self.fill_center(di, kernel, "-smi", np.full_like(di, 2)), 0)


if __name__ == "__main__":
    unittest.main()
