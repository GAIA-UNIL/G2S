"""Fold two flat layers in 3D, starting from a known vertical face."""
import matplotlib.pyplot as plt
import numpy as np
from g2s import g2s

# Grids use (z, y, x). Only the left face of the simulation is known.
ti = np.zeros((40, 16, 24), dtype=np.float32)
ti[8:12] = 1
ti[28:32] = 1
di = np.full((40, 16, 64), np.nan, dtype=np.float32)
di[:, :, 0] = ti[:, :, 0]

# Vary dip along x. A rotation about y has quaternion (0, sin(a/2), 0, cos(a/2)).
x = np.indices(di.shape)[2]
dip = np.deg2rad(35) * np.cos(3 * np.pi * x / di.shape[2])
rotation = np.zeros(di.shape + (4,), dtype=np.float32)
rotation[..., 1] = np.sin(dip / 2)
rotation[..., 3] = np.cos(dip / 2)

# Visit slices from left to right. Omit only the -rmi line for the flat comparison.
result = g2s("-a", "ds", "-ti", ti, "-di", di, "-dt", [1],
             "-sp", x.astype(np.float32),
             "-rmi", rotation,
             "-n", 48, "-th", 0, "-f", 0.01, "-s", 1927, "-j", 1)
simulation = result["simulation"]
np.testing.assert_array_equal(simulation[:, :, 0], ti[:, :, 0])

fig, axes = plt.subplots(1, 2, figsize=(9, 4), subplot_kw={"projection": "3d"})
for ax, data, title in zip(axes, [ti, simulation], ["Flat layers", "DS simulation"]):
    voxels = data.transpose(2, 1, 0).astype(bool)
    ax.voxels(voxels, facecolors="lightskyblue", edgecolor="none")
    ax.set_box_aspect(voxels.shape)
    ax.set_proj_type("ortho")
    ax.view_init(elev=17, azim=-72)
    ax.set_title(title)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
