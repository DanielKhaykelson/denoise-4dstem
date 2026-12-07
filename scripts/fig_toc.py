"""Table-of-contents graphic for Small Methods (110 mm wide x 20 mm high), three panels in a row: one diffraction
pattern by the standard treatment, the same pattern after the blind patch, and the microfibril direction map made from
single patterns. The position is one where the two treatments differ most (scripts/explore_toc_frames.py).
-> outputs/figures/fig_toc          usage: python scripts/fig_toc.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import fig_paper as fp
from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import dataset, load_paths
from denoise4dstem.filters import masked_gaussian
from denoise4dstem.geometry import Cart
from denoise4dstem.plotting import orient_rgb, save

import matplotlib.patheffects as pe  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

H, W, RMAX = fp.H, fp.W, fp.RMAX
POS = (43, 37)
MM = 1 / 25.4


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    grid = scan01_index("scan01", ds.W).reshape(H, W)
    X = np.load(paths.out("real_full", "scan01_Flattened.npz"))["X"].astype(np.float32)
    P = np.load(paths.out("real_full", "scan01_Blind_patch.npz"))["X"].astype(np.float32)
    bp = np.load(paths.out("real_maps.npz"))["scan01|Blind patch|az"].astype(float)
    C = Cart(float(ds.rmin), ds.nr, ds.nth, int(min(ds.rmin + ds.nr - 2, 94)))
    cen = C.r.shape[0] / 2
    vis = (~C.out) & (C.r <= RMAX)
    g2 = masked_gaussian(~C.out, 2.0)
    i = grid[POS]

    FW, FH = 62.6 * MM, 20 * MM  # cropped to the three panels for now; the journal format is 110 mm x 20 mm
    fig = plt.figure(figsize=(FW, FH))
    pw = FH / FW  # width of a square panel, fraction of the figure width
    x0 = (0.0, 0.5 - pw / 2, 1 - pw)
    for k, (im, lab, col) in enumerate(((g2(C(X[i])), "standard", "w"), (C(P[i]), "denoised", fp.PINK))):
        ax = fig.add_axes([x0[k], 0, pw, 1])
        fp.pat(ax, np.where(vis, im, np.nan), cen)
        ax.text(0.5, 0.5, lab, transform=ax.transAxes, color=col, fontsize=6, fontweight="bold", ha="center", va="center")
    axm = fig.add_axes([x0[2], 0, pw, 1])
    axm.imshow(orient_rgb((np.nan_to_num(bp).ravel() + 90) % 180).reshape(H, W, -1)[..., :3], interpolation="nearest", aspect="auto")
    yy, xx = np.mgrid[2:H:5, 2:W:5]
    t = np.deg2rad(bp[yy, xx])
    vy, vx = -np.sin(t), np.cos(t)
    axm.plot(np.stack([xx - 1.8 * vx, xx + 1.8 * vx]).reshape(2, -1), np.stack([yy - 1.8 * vy, yy + 1.8 * vy]).reshape(2, -1), color="k", lw=0.9, solid_capstyle="round")
    axm.set_xlim(-0.5, W - 0.5)
    axm.set_ylim(H - 0.5, -0.5)
    fp.clean(axm)
    t = axm.text(0.5, 0.5, "map", transform=axm.transAxes, color="w", fontsize=6, fontweight="bold", ha="center", va="center")
    t.set_path_effects([pe.withStroke(linewidth=1.5, foreground="k")])
    for ext in ("pdf", "png"):  # exact page size, no tight bounding box
        fig.savefig(str(paths.out("figures", "fig_toc")) + "." + ext, dpi=600)


if __name__ == "__main__":
    main()
