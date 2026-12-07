"""Export scan 1 as Cartesian 4D cubes (scan raster 50 x 48) for py4DSTEM: conventional (flattened) and blind patch.
Pixels outside the annulus are set to the median of the annulus of that pattern.
-> outputs/py4dstem/scan01_{Flattened,Blind_patch}.npy, mask.npy        usage: python scripts/89_py4dstem_export.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import dataset, load_paths
from denoise4dstem.geometry import Cart

H, W = 50, 48


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    idx = scan01_index("scan01", ds.W)
    C = Cart(float(ds.rmin), ds.nr, ds.nth, int(min(ds.rmin + ds.nr - 2, 94)))
    out = Path(paths.out("py4dstem", "mask.npy"))
    out.parent.mkdir(parents=True, exist_ok=True)
    np.save(out, np.stack([~C.out, C.r]))
    for m in ("Flattened", "Blind_patch"):
        X = np.load(paths.out("real_full", "scan01_%s.npz" % m))["X"].astype(np.float32)
        cube = np.zeros((H * W,) + C.r.shape, np.float32)
        for p in np.flatnonzero(idx >= 0):
            im = np.nan_to_num(C(X[idx[p]]))
            im[C.out] = np.median(im[~C.out])
            cube[p] = im
        np.save(out.parent / ("scan01_%s.npy" % m), cube.reshape(H, W, *C.r.shape))
        print(m, cube.shape)


if __name__ == "__main__":
    main()
