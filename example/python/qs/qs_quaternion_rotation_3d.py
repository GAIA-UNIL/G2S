"""Fold three horizontal beds with a spatially varying QS quaternion map."""
import numpy as np
from g2s import g2s

# NumPy axes are (z, y, x). Fix only the vertical column at the first corner.
z, y, x = np.indices((60, 16, 60))
ti = ((z - 7) % 20 < 5).astype(np.float32)
di = np.full_like(ti, np.nan)
di[:, 0, 0] = ti[:, 0, 0]

# Two cycles along x. The y term shifts the crests across the depth of the grid.
slope = 0.5
u = x + slope * y
angle = np.deg2rad(48) * np.cos(4 * np.pi * u / ti.shape[2])

# Rotate about the horizontal axis perpendicular to (1, slope, 0).
# QS reads the quaternion components in (qx, qy, qz, qw) order.
azimuth = np.arctan(slope)
s = np.sin(angle / 2)
rotation = np.stack((-np.sin(azimuth) * s, np.cos(azimuth) * s,
                     np.zeros_like(s), np.cos(angle / 2)), axis=-1).astype(np.float32)

# Follow the rotation map across the grid, using the periodic training image.
result = g2s("-a", "qs", "-ti", ti, "-di", di, "-dt", [1],
             "-rmi", rotation, "-cti", "-k", 1.2, "-n", 96,
             "-s", 123, "-j", 4, "-sp", u.astype(np.float32))
simulation = result["simulation"]
index = result["indexmap"]
time = result.get("time")
print("Simulation shape:", simulation.shape)
print("Index shape:", index.shape)
print("Elapsed:", time)
