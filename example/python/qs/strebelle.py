from urllib.request import urlopen

import numpy as np
from PIL import Image
from g2s import g2s

url = "https://raw.githubusercontent.com/GAIA-UNIL/G2S/master/browser/deploy/assets/Strebelle.png"
with urlopen(url, timeout=30) as source:
    ti = (np.asarray(Image.open(source)) >= 128).astype(np.float32)

di = np.full(ti.shape, np.nan, dtype=np.float32)
result = g2s("-a", "qs", "-ti", ti, "-di", di, "-dt", [1],
             "-n", 50, "-k", 1.2, "-s", 1927, "-j", 4)
simulation = result["simulation"]
assert simulation.shape == (250, 250)
assert np.isin(simulation, [0, 1]).all()
