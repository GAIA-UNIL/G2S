import numpy as np
from g2s import g2s

# Two related bands in a small synthetic training image.
y, x = np.indices((24, 24), dtype=np.float32)
guide = np.sin(x / 4) + np.cos(y / 5)
band = 0.6 * guide + 0.2 * np.sin(y / 2)
ti = np.stack((guide, band), axis=-1)

# Supply the first band everywhere and keep a few samples of the second.
di = ti.copy()
di[..., 1] = np.nan
di[::6, ::6, 1] = band[::6, ::6]
known = np.isfinite(di)
result = g2s("-a", "nds", "-ti", ti, "-di", di, "-dt", [0, 0],
             "-k", 8, "-nw", 0.5, "-s", 1927, "-j", 1)
simulation = result["simulation"]
assert np.isfinite(simulation).all()
np.testing.assert_array_equal(simulation[known], di[known])
