"""Simulate a categorical volume using a running G2S server with native ES."""
import os

import numpy as np
from g2s import g2s

# NumPy volumes use (z, y, x), with x varying fastest.
z, y, x = np.indices((12, 24, 32))
ti = (np.sin(x / 4 + z / 3) + np.cos(y / 3 - z / 4) > 0).astype(np.float32)
di = np.full_like(ti, np.nan)
# Keep eight observations along a vertical borehole.
di[:8, 8, 10] = ti[:8, 8, 10]

result = g2s("-a", "es", "-p", int(os.environ.get("G2S_TEST_PORT", "8128")),
             "-ti", ti, "-di", di, "-dt", [1], "-n", 16, "-M", 8, "-R", 8,
             "-k", 1.5, "-s", 731, "-j", 4, "-rmax", 6)
simulation = result["simulation"]
sources = result["indexmap"]
unknown = np.isnan(di)
np.testing.assert_array_equal(simulation[~unknown], di[~unknown])
np.testing.assert_array_equal(simulation[unknown], ti.ravel()[sources[unknown]])
print("Simulated volume", simulation.shape)
