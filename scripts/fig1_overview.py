"""Figure 1, one row read left to right: the experiment -> one recorded frame -> the blind patch -> the same frame
denoised -> the fibril-direction map.  Drawing helpers come from fig_overview.py.
-> outputs/figures/fig1_overview            usage: python scripts/fig1_overview.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

import fig_overview as old
from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import CAL_SCAN, STEP_SCAN_NM, dataset, load_paths
from denoise4dstem.data import load_halves
from denoise4dstem.filters import masked_gaussian
from denoise4dstem.geometry import Cart
from denoise4dstem.plotting import orient_rgb, save

import matplotlib.pyplot as plt  # noqa: E402

RMAX, POS = 92, old.POS
RED = "#c0392b"
FW, FH = 7.2, 1.95
PS, GAP = 1.2, 0.3  # panel size and gap, inches
TOP = 0.3  # room for the titles, inches


def clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def pat(ax, v, c):
    cm = plt.get_cmap("magma").copy()
    cm.set_bad("k")
    fin = np.isfinite(v)
    ax.imshow(v, cmap=cm, vmin=np.percentile(v[fin], 1), vmax=np.percentile(v[fin], 99.7), interpolation="bilinear")
    ax.set_xlim(c - RMAX - 2, c + RMAX + 2)
    ax.set_ylim(c + RMAX + 2, c - RMAX - 2)
    clean(ax)


def experiment(a):
    a.set_xlim(0, 10)
    a.set_ylim(0, 10)
    a.axis("off")
    a.add_patch(Polygon([[0.3, 5.6], [7.6, 5.6], [9.7, 7.6], [2.4, 7.6]], closed=True, fc="#e9dfc9", ec="0.3", lw=0.9))
    for q in range(9):
        x0 = 0.9 + q * 0.72
        a.plot([x0, x0 + 1.9], [5.8, 7.4], color="#8a6d3b", lw=1.4, alpha=0.9)
    a.add_patch(Polygon([[4.55, 10.0], [5.45, 10.0], [5.0, 6.6]], closed=True, fc="#5fa3e6", ec="none"))
    a.add_patch(Polygon([[3.0, 6.3], [7.0, 6.3], [8.8, 1.9], [1.2, 1.9]], closed=True, fc="#d9e8f7", ec="none", alpha=0.75))
    a.add_patch(Polygon([[0.0, 0.1], [8.2, 0.1], [10.0, 2.6], [1.8, 2.6]], closed=True, fc="0.82", ec="0.3", lw=0.9))
    a.text(5.9, 9.1, "probe", fontsize=8, va="center")
    a.text(5.0, 1.35, "detector" + chr(10) + "(charge sharing)", fontsize=7, ha="center", va="center", linespacing=0.95)


def patch(ax):
    nx, ny = 9, 9
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    for i in range(nx):
        for j in range(ny):
            ax.add_patch(Rectangle((i - 0.5, j - 0.5), 1, 1, fc="#f1e3ee", ec="0.72", lw=0.5))
    cx, cy = 4, 4
    ax.add_patch(Rectangle((cx - 1.5, cy - 3.5), 3, 7, fc="0.42", ec="0.1", lw=0.9))
    ax.add_patch(Rectangle((cx - 0.5, cy - 0.5), 1, 1, fc="#c8102e", ec="0.1", lw=0.9))
    for x0 in (-0.4, nx - 0.6):
        old.arrow(ax, (x0, cy), (cx - 0.6 if x0 < cx else cx + 0.6, cy), color="0.05", zorder=5)


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    C = Cart(float(ds.rmin), ds.nr, ds.nth, int(min(ds.rmin + ds.nr - 2, 94)))
    cen = C.r.shape[0] / 2
    vis = (~C.out) & (C.r <= RMAX)
    g1 = masked_gaussian(~C.out, 1.0)
    A, B = load_halves(paths, ds)
    k = scan01_index("scan01", ds.W)[POS]
    raw = (A[k] + B[k]).astype(np.float32)
    den = np.load(paths.out("real_full", "scan01_Blind_patch.npz"))["X"][k].astype(np.float32)
    del A, B
    bp = np.load(paths.out("real_maps.npz"))["scan01|Blind patch|az"].astype(float)
    H, W = bp.shape

    fig = plt.figure(figsize=(FW, FH))
    x0 = (FW - 5 * PS - 4 * GAP) / 2
    y0 = (FH - TOP - PS) / 2
    titles = ("scan", "one frame", "blind patch", "denoised", "fibril map")
    cols = ("k", "k", RED, RED, RED)
    axs = []
    for j in range(5):
        ax = fig.add_axes([(x0 + j * (PS + GAP)) / FW, y0 / FH, PS / FW, PS / FH])
        axs.append(ax)
        fig.text((x0 + j * (PS + GAP) + PS / 2) / FW, (y0 + PS + 0.07) / FH, titles[j], fontsize=9, fontweight="bold", ha="center", va="bottom", color=cols[j])
        fig.text((x0 + j * (PS + GAP) + 0.02) / FW, (y0 + PS + 0.07) / FH, "abcde"[j], fontsize=12, fontweight="bold", ha="left", va="bottom")
        if j:
            xa = (x0 + j * (PS + GAP) - GAP + 0.04) / FW
            fig.add_artist(FancyArrowPatch((xa, (y0 + PS / 2) / FH), (xa + (GAP - 0.08) / FW, (y0 + PS / 2) / FH), transform=fig.transFigure, arrowstyle="-|>", mutation_scale=14, lw=1.6, color="k"))
    experiment(axs[0])
    pat(axs[1], np.where(vis, g1(C(raw)), np.nan), cen)
    patch(axs[2])
    pat(axs[3], np.where(vis, g1(C(den)), np.nan), cen)
    axs[4].imshow(orient_rgb((np.nan_to_num(bp).ravel() + 90) % 180).reshape(H, W, -1)[..., :3], interpolation="nearest")
    clean(axs[4])
    import matplotlib as mpl

    with mpl.rc_context():  # fig_paper sets its own font sizes on import
        from fig_paper import bar, direction_key
    direction_key(axs[4], rect=(0.03, 0.03, 0.27, 0.27))
    inv_nm = 1.0 / CAL_SCAN  # detector pixels per nm^-1
    bar(axs[1], cen + RMAX - 34 - inv_nm / 2, cen + RMAX - 5, inv_nm, "1 nm$^{-1}$", fs=7, lw=2.2)
    L = 500 / STEP_SCAN_NM
    axs[4].plot([W - 3 - L, W - 3], [H - 3.5, H - 3.5], color="k", lw=2.5, solid_capstyle="butt")
    axs[4].text(W - 3, H - 5, "500 nm", fontsize=7.5, fontweight="bold", ha="right", va="bottom")
    save(fig, paths.out("figures", "fig1_overview"))


if __name__ == "__main__":
    main()
