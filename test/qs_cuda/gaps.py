"""Integration tests against a separately started native G2S server."""
import argparse
import time

import numpy as np


def run(case, port, workers, devices, side=240, seed=20261212):
    from g2s import g2s

    binary = case in ("binary2", "binary3")
    dim = 3 if case == "binary3" else 2
    labels = [0, 1] if binary else [3, 8, 41]
    dt = [1]
    n, k = 32, 1.5
    extra = []
    if case == "mixed":
        dt, n, k = [1, 0, 1], 12, 3
    if case == "missing":
        dt, n, k = [1, 0], 16, 2.5
    if case == "circular":
        extra, n, k = ["-cti"], 8, 1
    if case == "multiple":
        n, k = 12, 2
    if case == "verbatim":
        extra, n, k = ["-nV"], 8, 4
    if case == "varying":
        y, x = np.indices((side, side))
        extra = ["-ni", np.where(x < side//2, 8, 24).astype("f4"),
                 "-kvi", np.where(y < side//2, 1, 3.5).astype("f4")]

    def slabs(shape, classes):
        field = np.zeros(shape, dtype="f4")
        for slab, value in zip(np.array_split(field, len(classes)), classes):
            slab[:] = value
        if len(dt) == 1:
            return field
        channels = [field, (field == 8).astype("f4") * 0.75 - 0.25]
        if len(dt) == 3:
            channels.append(np.where(field == 41, -11, 17).astype("f4"))
        return np.stack(channels, axis=-1)

    shape = (side,)*dim
    ti_shape = (42, 33, 39) if dim == 3 else (101, 137)
    tis = [slabs(ti_shape, labels)]
    if case == "missing":
        tis[0][::7, ::6] = np.nan
    if case == "multiple":
        tis = [slabs((83, 91), [3, 8]), slabs((137, 103), [41])]
    reference = slabs(shape, labels)
    di = reference.copy()
    stride = 6 if dim == 3 else 10
    assert side % (len(labels) * stride) == 0
    gap = (slice(stride//2, None, stride),)*dim
    di[gap] = np.nan
    flags = ["-W_CUDA", *devices] if devices else []
    start = time.monotonic()
    out = g2s("-p", port, "-sa", "127.0.0.1", "-silent", "-a", "qs", "-ti", *tis,
              "-di", di, "-dt", dt, "-n", n, "-k", k, "-j", workers, "-s", seed,
              "-wPO", *extra, *flags)
    wall = time.monotonic() - start
    sim, idx = out["simulation"], out["indexmap"]
    np.testing.assert_array_equal(sim, reference)
    ids = idx[gap].ravel()
    expected = reference[gap].reshape(-1, len(dt))
    assert ids.size == len(expected)
    # Check every face at the returned source, including the selected TI and boundary.
    for j, ti in enumerate(tis):
        use = ids % len(tis) == j
        assert use.any()
        source = ti.reshape(*ti.shape[:dim], len(dt))
        coords = np.array(np.unravel_index(ids[use]//len(tis), source.shape[:dim]))
        np.testing.assert_array_equal(source[tuple(coords)], expected[use])
        for axis in range(dim):
            for shift in (-1, 1):
                adjacent = coords.copy()
                adjacent[axis] += shift
                if case == "circular":
                    adjacent[axis] %= source.shape[axis]
                assert adjacent[axis].min() >= 0 and adjacent[axis].max() < source.shape[axis]
                values = source[tuple(adjacent)]
                known = np.isfinite(values)
                np.testing.assert_array_equal(values[known], expected[use][known])
    return out, wall, dict(gaps=int(ids.size), correct_centres=int(ids.size), n=n, k=k, case=case)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8128)
    parser.add_argument("--uuid", required=True, help="Full UUID of a GPU visible to the server")
    args = parser.parse_args()
    for name in ("binary2", "binary3", "mixed", "missing", "multiple", "circular", "varying", "verbatim"):
        _, _, result = run(name, args.port, 1, [args.uuid], side=48 if name == "binary3" else 240)
        print(result)
