"""Three horizontal beds to a folded aquifer, inspired by Mariethoz & Kelly (2011).

Figure 11b,d, https://doi.org/10.1029/2011WR010412. The locations are estimates
from panel a. The central conditioning section and simulation path are ours.
Requires a running G2S server with native DS, NumPy and Matplotlib.
"""
import matplotlib.pyplot as plt
import numpy as np
from g2s import g2s
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

# Three beds in a 40³ training image. Arrays are indexed by (z, y, x), z up.
ti = np.zeros((40, 40, 40), dtype=np.float32)
for base in (3, 16, 29):
    ti[base:base + 6] = 1

# Six (x, y, z, dip in degrees) observations on the front and back faces.
observations = [(45, 0, 40, 60), (100, 0, 85, -20), (160, 0, 50, -40),
                (0, 149, 70, -50), (60, 149, 40, 15), (120, 149, 80, 45)]
shape = (120, 150, 180)
z, y, x = np.ogrid[:120, :150, :180]
sine = np.zeros(shape)
cosine = np.zeros(shape)
nearest2 = np.full(shape, np.inf)
for px, py, pz, degrees in observations:
    d2 = (x - px)**2 + (y - py)**2 + (z - pz)**2
    nearest2 = np.minimum(nearest2, d2)
    weight = 1 / np.maximum(d2, 1e-10)
    sine += weight * np.sin(np.deg2rad(degrees))
    cosine += weight * np.cos(np.deg2rad(degrees))

# Equations 4 and 5. We use the grid diagonal for S and draw one angle per cell.
dip = np.arctan2(sine, cosine)
tolerance = np.deg2rad(90) * np.sqrt(nearest2) / np.linalg.norm(shape)
dip += tolerance * np.random.RandomState(42).uniform(-1, 1, shape)
rotation = np.zeros(shape + (4,), dtype=np.float32)
rotation[..., 1] = -np.sin(dip / 2)  # positive dip rises towards increasing x
rotation[..., 3] = np.cos(dip / 2)

# Repeat the training profile at x = 90 and grow outwards on both sides.
di = np.full(shape, np.nan, dtype=np.float32)
di[:, :, 90] = np.tile(ti[:, :, 0], (3, 4))[:, :150]
path = np.abs(x - 90) + np.random.RandomState(1927).random_sample(shape)
result = g2s("-a", "ds", "-ti", ti, "-di", di, "-dt", [1],
             "-rmi", rotation, "-sp", path.astype(np.float32),
             "-ki", np.ones((5, 5, 5), dtype=np.float32),
             "-n", 25, "-th", 0.1, "-f", 0.0008, "-s", 1927, "-j", 4)
simulation = result["simulation"]
np.testing.assert_array_equal(simulation[:, :, 90], di[:, :, 90])

# Draw just the exposed faces in one collection per grid. Only the plot is subsampled.
fig, axes = plt.subplots(1, 2, figsize=(10, 5), subplot_kw={"projection": "3d"})
for ax, data, step, title in zip(axes, [ti, simulation], [1, 2], ["Three beds", "Folded aquifer"]):
    cells = data[::step, ::step, ::step].transpose(2, 1, 0).astype(bool)
    faces, colors = [], []
    for axis, color in enumerate(["#829ab4", "#b8c9da", "#e2edf6"]):
        u, v = np.delete(np.eye(3), axis, axis=0)
        corners = np.array([0 * u, u, u + v, v])
        boundary = np.diff(cells.astype(int), axis=axis, prepend=0, append=0)
        starts = np.argwhere(boundary)
        faces.append(starts[:, None, :] + corners)
        colors.extend([color] * len(starts))
    ax.add_collection3d(Poly3DCollection(np.concatenate(faces), facecolors=colors, antialiased=False))
    ax.set(xlim=(0, cells.shape[0]), ylim=(0, cells.shape[1]), zlim=(0, cells.shape[2]))
    ax.set_box_aspect(cells.shape)
    ax.view_init(elev=13, azim=-66)
    ax.set_title(title)
    ax.set_axis_off()
plt.tight_layout()
plt.show()
