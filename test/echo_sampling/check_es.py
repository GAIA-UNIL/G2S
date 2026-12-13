"""Integration tests against a running native G2S server on the loopback interface."""
import os
import unittest

import numpy as np
from g2s import g2s


def simulate(ti, di, *args, algorithm="es", jobs=1, categorical=False, seed=731):
    return g2s("-sa", "127.0.0.1", "-p", int(os.environ.get("G2S_TEST_PORT", "8128")),
               "-a", algorithm, "-ti", ti, "-di", di, "-dt", [int(categorical)],
               "-s", seed, "-j", jobs, "-silent", *args)


class EchoSampling(unittest.TestCase):
    def check_sources(self, result, ti, di):
        values, sources = result["simulation"], result["indexmap"]
        self.assertEqual(values.shape, di.shape)
        self.assertEqual(sources.shape, di.shape)
        hard = np.isfinite(di)
        np.testing.assert_array_equal(values[hard], di[hard])
        self.assertTrue(np.all(sources[hard] == np.iinfo(np.uint32).max))
        self.assertTrue(np.all(sources[~hard] < ti.size))
        np.testing.assert_array_equal(values[~hard], ti.ravel()[sources[~hard]])

    def test_schedule_independence(self):
        for shape, grid in [((11, 13), (8, 10)), ((7, 9, 11), (5, 6, 8))]:
            for categorical in (False, True):
                with self.subTest(shape=shape, categorical=categorical):
                    ti = np.random.default_rng(42).standard_normal(shape).astype(np.float32)
                    if categorical:
                        ti = (ti > 0).astype(np.float32)
                    di = np.full(grid, np.nan, np.float32)
                    di.flat[0], di.flat[-1] = ti.flat[0], ti.flat[-1]
                    options = ("-n", 8, "-M", 5, "-R", 3, "-k", 1.5, "-alpha", 1.0,
                               "-R-early", 6, "-early-frac", 0.1, "-R-val", 2,
                               "-val-tol", 0.05, "-penalty", 0.1)
                    one = simulate(ti, di, *options, jobs=1, categorical=categorical)
                    many = simulate(ti, di, *options, jobs=4, categorical=categorical)
                    optimized = simulate(ti, di, *options, "-wPO", jobs=4, categorical=categorical)
                    self.check_sources(one, ti, di)
                    for key in ("simulation", "indexmap"):
                        np.testing.assert_array_equal(many[key], one[key])
                        np.testing.assert_array_equal(optimized[key], one[key])

    def test_echo_across_slices(self):
        # The only allowed lag points to the preceding slice. A unique hard
        # value forces the first source, then each cell must echo its neighbor.
        ti = np.arange(9 * 5 * 3, dtype=np.float32).reshape(9, 5, 3)
        di = np.full((4, 3, 3), np.nan, np.float32)
        di[0, 1, 1] = ti[3, 2, 1]
        path = np.full_like(di, -np.inf)
        path[1:, 1, 1] = [1, 2, 3]
        kernel = np.zeros((3, 3, 3), np.float32)
        kernel[0, 1, 1] = 1
        result = simulate(ti, di, "-sp", path, "-ki", kernel, "-n", 1,
                          "-M", 1, "-R", 0, "-k", 1, jobs=4)
        np.testing.assert_array_equal(result["simulation"][:, 1, 1], ti[3:7, 2, 1])
        np.testing.assert_array_equal(result["indexmap"][1:, 1, 1], ti[4:7, 2, 1])
        masked = np.isneginf(path) & np.isnan(di)
        self.assertTrue(np.all(np.isnan(result["simulation"][masked])))
        self.assertTrue(np.all(result["indexmap"][masked] == np.iinfo(np.uint32).max))

    def test_no_informed_neighbors_and_aliases(self):
        ti = np.arange(5 * 7, dtype=np.float32).reshape(5, 7)
        di = np.full((6, 9), np.nan, np.float32)
        table = np.stack((ti, ti[::-1]), axis=-1)
        options = ("-n", 12, "-M", 4, "-R", 0, "-kcoh", table)
        expected = simulate(ti, di, *options)
        self.check_sources(expected, ti, di)
        for name in ("ES", "EchoSampling"):
            other = simulate(ti, di, *options, algorithm=name, jobs=4)
            np.testing.assert_array_equal(other["indexmap"], expected["indexmap"])

    def test_all_hard_data(self):
        ti = np.arange(35, dtype=np.float32).reshape(5, 7)
        self.check_sources(simulate(ti, ti), ti, ti)

    def test_restricted_echo_proposals(self):
        # The two hard values propose centers 1 and 8. The globally closest
        # pattern at 11 must not enter the list without exploration.
        ti = np.full((2, 10), 90, dtype=np.float32)
        ti[0, 0], ti[0, 9] = 0, 10
        ti[1, :3] = [1, 91, 9]
        di = np.full((2, 3), np.nan, np.float32)
        di[0, 0], di[0, 2] = 0, 10
        path = np.full_like(di, -np.inf)
        path[0, 1] = 0
        result = simulate(ti, di, "-n", 2, "-rmax", 1, "-M", 1, "-R", 0,
                          "-k", 1, "-sp", path)
        self.assertEqual(result["indexmap"][0, 1], 1)
        self.assertEqual(result["simulation"][0, 1], 90)

    def test_small_ti_and_penalty_curve(self):
        for rank in (2, 3):
            ti = np.ones((1,) * rank, np.float32)
            di = np.full((3,) * rank, np.nan, np.float32)
            result = simulate(ti, di, "-n", 8, "-penalty", [0.01] * 64, "-wPO", jobs=4)
            self.check_sources(result, ti, di)

    def test_invalid_inputs(self):
        ti = np.arange(63, dtype=np.float32).reshape(7, 9)
        di = np.full((6, 5), np.nan, np.float32)
        with self.assertRaisesRegex(Exception, "matching rank"):
            simulate(ti, di[None, ...])
        with self.assertRaisesRegex(Exception, "fully informed"):
            simulate(ti * np.nan, di)
        with self.assertRaisesRegex(Exception, "odd sizes"):
            simulate(ti, di, "-ki", np.ones((2, 2), np.float32))
        with self.assertRaisesRegex(Exception, "Invalid value for -M"):
            simulate(ti, di, "-M", 0)

    def test_shared_driver(self):
        # Use continuous data because DS postprocesses categorical singletons.
        ti = np.random.default_rng(42).random((6, 7, 8), dtype=np.float32)
        di = np.full((4, 5, 6), np.nan, np.float32)
        for name, options in [("qs", ("-k", 1)), ("ds", ("-th", 0.1, "-f", 0.5))]:
            with self.subTest(algorithm=name):
                result = simulate(ti, di, "-n", 4, "-wPO", *options, algorithm=name, jobs=2)
                self.check_sources(result, ti, di)


if __name__ == "__main__":
    unittest.main()
