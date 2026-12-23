from urllib.request import urlopen

import numpy as np
from PIL import Image
from g2s import g2s

url = "https://raw.githubusercontent.com/GAIA-UNIL/G2S/master/browser/deploy/assets/Stone.png"
with urlopen(url, timeout=30) as source:
    ti = np.asarray(Image.open(source), dtype=np.float32) / 255

di = np.full(ti.shape, np.nan, dtype=np.float32)
result = g2s("-a", "es", "-ti", ti, "-di", di, "-dt", [0],
             "-n", 32, "-M", 8, "-R", 8, "-k", 1.5, "-s", 1927, "-j", 4)
simulation = result["simulation"]
assert simulation.shape == (200, 200)
assert np.isfinite(simulation).all()
np.testing.assert_array_equal(simulation, ti.ravel()[result["indexmap"]])
