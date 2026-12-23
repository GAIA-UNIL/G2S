"""Compare half-size and double-size blocks on the same 24³ grid."""
import numpy as np
from g2s import g2s

z, y, x = np.indices((24, 24, 24))
block = 6
ti = ((x // block + y // block + z // block) % 2).astype(np.float32)
path = (x + y + z).astype(np.float32)


def simulate(factor):
    # Mark three thin edges of the first block, then grow out from that corner.
    # This keeps the alternating blocks aligned, especially at double scale.
    width = int(block * factor)
    di = np.full_like(ti, np.nan)
    di[:2, :2, :width] = 0
    di[:2, :width, :2] = 0
    di[:width, :2, :2] = 0

    scale = np.full_like(ti, factor)  # One isotropic factor for x, y and z.
    result = g2s("-a", "qs", "-ti", ti, "-di", di, "-dt", [1],
                 "-smi", scale, "-cti", "-k", 1.2, "-n", 64,
                 "-s", 123, "-j", 4, "-sp", path)
    return result["simulation"]


smaller = simulate(0.5)
larger = simulate(2.0)
for label, grid in [("Training", ti), ("½×", smaller), ("2×", larger)]:
    # Count the blocks crossing the first row along each axis.
    counts = [1 + int(np.count_nonzero(np.diff(line)))
              for line in (grid[0, 0, :], grid[0, :, 0], grid[:, 0, 0])]
    print(label, "blocks along x, y, z:", counts)
