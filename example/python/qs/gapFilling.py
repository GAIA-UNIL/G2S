from urllib.request import urlopen

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image
from g2s import g2s

url = "https://raw.githubusercontent.com/GAIA-UNIL/G2S/master/browser/deploy/assets/Stone.png"
with urlopen(url, timeout=30) as source:
    image = np.asarray(Image.open(source), dtype=np.float32) / 255

image[60:140, 60:140] = np.nan
known = np.isfinite(image)
result = g2s("-a", "qs", "-ti", image, "-di", image, "-dt", [0],
             "-k", 1.2, "-n", 25, "-s", 1927, "-j", 4)
simulation = result["simulation"]
assert np.isfinite(simulation).all()
np.testing.assert_array_equal(simulation[known], image[known])

fig, axes = plt.subplots(1, 2, figsize=(7, 4))
for ax, data, title in zip(axes, [image, simulation], ["Missing cells", "QS result"]):
    ax.imshow(data, cmap="gray", vmin=0, vmax=1)
    ax.set_title(title)
    ax.axis("off")
plt.show()
