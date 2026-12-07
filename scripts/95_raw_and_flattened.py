"""Step 1 of the standard analysis: what the frames look like.  Scan 1, six positions (the ones of 91_fig_py4dstem.py).
row 1  raw detector counts in the annulus used (r 36-92 px), colour scale 1-99.7 percentile, nothing else done;
row 2  the same frame after the polar unroll and azimuthal-median subtraction ("flattened"), back in Cartesian, no smoothing;
row 3  flattened + Gaussian (sigma 2 px): the "conventional" frame used so far.
Printed: counts per frame and per pixel inside the annulus (r 36-104 px).
-> outputs/figures/explore_raw_and_flattened        usage: python scripts/95_raw_and_flattened.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import h5py
import numpy as np

from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import dataset, load_paths
from denoise4dstem.filters import masked_gaussian
from denoise4dstem.geometry import Cart
from denoise4dstem.noise import DoseFile
from denoise4dstem.plotting import apply, framed, panel, save

apply()
import matplotlib.pyplot as plt  # noqa: E402

H, W, RMAX = 50, 48, 92


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    grid = scan01_index("scan01", ds.W).reshape(H, W)
    rng = np.random.default_rng(1)
    pos = [(int(a), int(b)) for a, b in zip(rng.integers(2, H - 2, 6), rng.integers(2, W - 2, 6))]
    D = DoseFile(paths.clean_h5(ds), ds)
    X = np.load(paths.out("real_full", "scan01_Flattened.npz"))["X"].astype(np.float32)
    C = Cart(float(ds.rmin), ds.nr, ds.nth, int(min(ds.rmin + ds.nr - 2, 94)))
    cen = C.r.shape[0] / 2
    vis = (~C.out) & (C.r <= RMAX)
    g2 = masked_gaussian(~C.out, 2.0)
    cm = plt.get_cmap("magma").copy()
    cm.set_bad("white")
    fig, axs = plt.subplots(3, 6, figsize=(7.2, 4.0))
    fig.subplots_adjust(left=0.085, right=0.995, top=0.94, bottom=0.01, wspace=0.04, hspace=0.05)
    rows = ("raw counts", "flattened", "flattened\n+ Gaussian 2 px")
    with h5py.File(D.path, "r") as f:
        for k, (y, x) in enumerate(pos):
            i = grid[y, x]
            raw = D.frame(f, i).astype(np.float32)
            n = raw.shape[0] // 2
            yy, xx = np.mgrid[-n:n, -n:n]
            rr = np.hypot(yy + 0.5, xx + 0.5)
            ann = (rr >= ds.rmin) & (rr <= ds.rmin + ds.nr)
            print("row %2d col %2d: %6.0f counts in the frame, %5.0f in the annulus, %.3f per pixel there, max pixel %d" % (y, x, raw.sum(), raw[ann].sum(), raw[ann].mean(), raw[ann].max()))
            ax = axs[0, k]
            show = ann & (rr <= RMAX)
            ax.imshow(np.where(show, raw, np.nan), cmap=cm, vmin=np.percentile(raw[show], 1), vmax=np.percentile(raw[show], 99.7), interpolation="nearest")
            ax.set_xlim(n - RMAX - 1, n + RMAX + 1)
            ax.set_ylim(n + RMAX + 1, n - RMAX - 1)
            ax.set_title("row %d, col %d" % (y, x), fontsize=7)
            im = C(X[i])
            for j, v in ((1, im), (2, g2(im))):
                v = np.where(vis, v, np.nan)
                fin = np.isfinite(v)
                axs[j, k].imshow(v, cmap=cm, vmin=np.percentile(v[fin], 1), vmax=np.percentile(v[fin], 99.7), interpolation="nearest" if j == 1 else "bilinear")
                axs[j, k].set_xlim(cen - RMAX - 1, cen + RMAX + 1)
                axs[j, k].set_ylim(cen + RMAX + 1, cen - RMAX - 1)
            for j in range(3):
                framed(axs[j, k], lw=0.4)
                if k == 0:
                    axs[j, k].set_ylabel(rows[j], fontsize=7.5)
    save(fig, paths.out("figures", "explore_raw_and_flattened"))
    save(fig, paths.out("figures", "figS_raw_flattened"))  # the name used in the SI


if __name__ == "__main__":
    main()
