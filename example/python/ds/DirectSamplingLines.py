"""Bend four parallel stripes with a local rotation map."""
import matplotlib.pyplot as plt
import numpy as np
from g2s import g2s

# Four white stripes, each four cells thick.
row, _ = np.indices((32, 32))
ti = (row // 4 % 2).astype(np.float32)
di = np.full((144, 144), np.nan, dtype=np.float32)

# The angle varies from 0 to 70 degrees. DS can vary it locally by another 5°.
y, x = np.indices(di.shape)
angle = 35 + 35 * np.sin(2 * np.pi * (x + y) / 144)
rotation = np.deg2rad(angle).astype(np.float32)
tolerance = np.full_like(di, np.deg2rad(5))

# For the unrotated comparison, omit the line with -rmi and -rti.
result = g2s("-a", "ds", "-ti", ti, "-di", di, "-dt", [1],
             "-rmi", rotation, "-rti", tolerance,
             "-n", 24, "-th", 0, "-f", 0.05, "-s", 1927, "-j", 1)
simulation = result["simulation"]

fig, axes = plt.subplots(1, 2, figsize=(7, 4))
for ax, data, title in zip(axes, [ti, simulation], ["Parallel lines", "DS simulation"]):
    ax.imshow(data, cmap="gray", interpolation="nearest", vmin=0, vmax=1)
    ax.set_title(title)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
