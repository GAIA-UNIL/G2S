"""Store a (z, y, x) volume as a tiled PNG for the 3D viewer."""
import argparse
import math
from pathlib import Path

import numpy as np
from PIL import Image


def pack_volume(cells, preview, value_range=None):
    """Write the slice data next to the named preview and return (x, y, z)."""
    if cells.ndim != 3 or not cells.size or not np.isfinite(cells).all():
        raise ValueError("Expected a nonempty finite array with axes (z, y, x)")
    if value_range is None:
        if not np.all((cells == 0) | (cells == 1)):
            raise ValueError("For a continuous variable, specify the shared display range")
        values = cells.astype(bool, copy=False)
        suffix = "-slices.png"
    else:
        low, high = value_range
        if not (math.isfinite(low) and math.isfinite(high) and low < high
                and low <= cells.min() and cells.max() <= high):
            raise ValueError("The display range must cover every value in the volume")
        values = np.rint((cells.astype(float) - low) * 255 / (high - low)).astype(np.uint8)
        suffix = "-continuous-slices.png"
    nz, ny, nx = cells.shape
    columns = min(nz, math.ceil(math.sqrt(nz * ny / nx)))
    rows = math.ceil(nz / columns)
    tiles = np.zeros((rows * columns, ny, nx), dtype=values.dtype)
    tiles[:nz] = values
    atlas = tiles.reshape(rows, columns, ny, nx).transpose(0, 2, 1, 3)
    preview = Path(preview)
    dest = preview.with_name(preview.stem + suffix)
    Image.fromarray(atlas.reshape(rows * ny, columns * nx)).save(dest, optimize=True)
    return nx, ny, nz


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("array", type=Path, help="Volume saved by numpy.save (.npy)")
    parser.add_argument("preview", type=Path, help="Path of the corresponding preview PNG")
    parser.add_argument("--range", dest="value_range", nargs=2, type=float, metavar=("MIN", "MAX"),
                        help="Encode continuous values on the same scale for both grids")
    args = parser.parse_args()
    print(list(pack_volume(np.load(args.array, allow_pickle=False), args.preview, args.value_range)))
