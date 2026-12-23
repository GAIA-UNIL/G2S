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

    def test_adaptive_rank(self):
        for shape in ((31,), (3, 4, 5, 6)):
            with self.subTest(shape=shape):
                ti = np.random.default_rng(42).standard_normal(shape).astype(np.float32)
                di = np.full(shape, np.nan, np.float32)
                di.flat[::11] = 9
                args = ("-n", 8, "-R-adaptive", 16, "-adaptive-batch", 4)
                result = simulate(ti, di, *args)
                self.check_sources(result, ti, di)
                parallel = simulate(ti, di, *args, jobs=4)
                np.testing.assert_array_equal(result["indexmap"], parallel["indexmap"])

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

    def test_nd_rank_and_schedule(self):
        for shape in [(27,), (3, 5, 2, 4), (2,)*13, (2,)*16]:
            with self.subTest(rank=len(shape)):
                ti = np.random.default_rng(42).random(shape, dtype=np.float32)
                di = np.full(shape, np.nan, np.float32)
                di.flat[0], di.flat[-1] = ti.flat[0], ti.flat[-1]
                options = ("-n", 8, "-M", 6, "-R", 2, "-alpha", 1, "-penalty", 0.1)
                one = simulate(ti, di, *options)
                many = simulate(ti, di, *options, jobs=4)
                self.check_sources(one, ti, di)
                for key in ("simulation", "indexmap"):
                    np.testing.assert_array_equal(one[key], many[key])

    def test_thirteenth_axis(self):
        # The slowest axis is the thirteenth in G2S image order.
        shape = (4,) + (2,)*12
        ti = np.arange(np.prod(shape), dtype=np.float32).reshape(shape)
        di = np.full((3,) + shape[1:], np.nan, np.float32)
        line = (slice(None),) + (0,)*12
        di[line][0] = ti[line][1]
        path = np.full_like(di, -np.inf)
        path[line][1:] = [1, 2]
        kernel = np.zeros((3,) + (1,)*12, np.float32)
        kernel[0] = 1
        result = simulate(ti, di, "-sp", path, "-ki", kernel, "-n", 1,
                          "-M", 1, "-R", 0, "-k", 1, jobs=4)
        np.testing.assert_array_equal(result["simulation"][line], ti[line][1:])
        np.testing.assert_array_equal(result["indexmap"][line][1:], [8192, 12288])
        masked = np.isneginf(path) & np.isnan(di)
        self.assertTrue(np.all(np.isnan(result["simulation"][masked])))
        self.assertTrue(np.all(result["indexmap"][masked] == np.iinfo(np.uint32).max))

    def test_13d_radius_matches_explicit_kernel(self):
        # Binary axes bound each lag to {-1, 0, 1}. Both inputs must produce
        # the same neighbours in the same order, including distance ties.
        shape = (2,)*13
        ti = np.random.default_rng(9).integers(0, 3, shape).astype(np.float32)
        di = np.full(shape, np.nan, np.float32)
        di.flat[0], di.flat[-1] = ti.flat[0], ti.flat[-1]
        d2 = sum(x*x for x in np.ogrid[(slice(-1, 2),)*13])
        kernel = (d2 <= 4).astype(np.float32)
        args = ("-n", 8, "-M", 5, "-R", 2)
        ball = simulate(ti, di, *args, "-rmax", 2, categorical=True)
        explicit = simulate(ti, di, *args, "-ki", kernel, jobs=4, categorical=True)
        self.check_sources(ball, ti, di)
        for key in ("simulation", "indexmap"):
            np.testing.assert_array_equal(ball[key], explicit[key])

    def test_weighted_kernel(self):
        # The left observation proposes TI centre 1, the right proposes 4.
        # Each misses the other observation by one, so the weights decide.
        ti = np.array([0, 7, 9, 1, 8, 10], np.float32)
        di = np.array([0, np.nan, 10], np.float32)
        for weights, expected in [([2, 0, 1], 1), ([1, 0, 2], 4)]:
            kernel = np.array(weights, np.float32)
            result = simulate(ti, di, "-ki", kernel, "-n", 2, "-M", 1, "-R", 0, "-k", 1)
            self.check_sources(result, ti, di)
            self.assertEqual(result["indexmap"][1], expected)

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
        with self.assertRaisesRegex(Exception, "-storage expects"):
            simulate(ti, di, "-storage", "unknown")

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
