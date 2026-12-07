"""Two options for the (110) figure (replacing the ratio map).
1  fig4_110_opt1: a single frame, standard beside blind patch, with the inner (110) arc marked; then the fibril
   direction map from the (110) ring alone.  The position is at the 90th percentile of the blind-patch (110) arc
   strength in the lower layer (a good but not the best frame).
2  fig4_110_opt2: the (110) direction map; histogram of the (110)/(200) intensity ratio over the scan, standard and
   blind patch (outputs/ratio_scan1.npz); cartoon of fibrils turned at random about their axis.
-> outputs/figures/fig4_110_opt1, fig4_110_opt2          usage: python scripts/fig4_options.py
"""

import importlib
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from matplotlib.patches import Polygon

import fig45_110_fine as f4
import fig_paper as fp
from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import CAL_SCAN, dataset, load_paths
from denoise4dstem.filters import masked_gaussian
from denoise4dstem.geometry import Cart

from denoise4dstem.plotting import save

import matplotlib.pyplot as plt  # noqa: E402

H, W, RMAX = fp.H, fp.W, fp.RMAX
RED, DARK, PINK = fp.RED, fp.DARK, fp.PINK
FW = 7.2


def pencils_row(ax):
    ax.set_xlim(0, 3)
    ax.set_ylim(0, 1.45)
    ax.set_aspect("equal")
    ax.axis("off")
    for i, t in enumerate(np.deg2rad([10, 75, 140])):
        c = np.array([0.5 + i, 0.45])
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        hexa = np.array([[0.4, 0.0], [0.22, 0.33], [-0.22, 0.33], [-0.4, 0.0], [-0.22, -0.33], [0.22, -0.33]])
        ax.add_patch(Polygon(c + hexa @ R.T, closed=True, fc="#e9dfc9", ec="0.25", lw=1.0))
        for o in (-0.17, 0.0, 0.17):
            seg = np.array([[-0.24, o], [0.24, o]]) @ R.T + c
            ax.plot(seg[:, 0], seg[:, 1], color="#8a6d3b", lw=1.8, solid_capstyle="round")
    ax.text(1.5, 1.2, "fibrils end-on, turned at random", fontsize=9, fontweight="bold", ha="center", va="center")


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    idx = scan01_index("scan01", ds.W)
    grid = idx.reshape(H, W)
    X = np.load(paths.out("real_full", "scan01_Flattened.npz"))["X"].astype(np.float32)
    P = np.load(paths.out("real_full", "scan01_Blind_patch.npz"))["X"].astype(np.float32)
    d110 = f4.raster(f4.direction(P, ds, ds.r110), idx)
    k = int(round(ds.r110 - ds.rmin))
    s110 = f4.raster(np.abs(np.fft.rfft(P[:, k - 5 : k + 6].mean(1), axis=-1)[:, 2]), idx)
    arc = np.load(paths.out("ratio_scan1.npz"))["arc"]

    # ================= option 1
    low = np.zeros((H, W), bool)
    low[18:, 3:-3] = True
    low &= np.isfinite(s110)
    target = np.percentile(s110[low], 90)
    y, x = np.unravel_index(np.argmin(np.where(low, np.abs(s110 - target), np.inf)), (H, W))
    i = grid[y, x]
    print("option 1 position", (y, x))
    C = Cart(float(ds.rmin), ds.nr, ds.nth, int(min(ds.rmin + ds.nr - 2, 94)))
    cen = C.r.shape[0] / 2
    vis = (~C.out) & (C.r <= RMAX)
    g2 = masked_gaussian(~C.out, 2.0)
    HW = 2.15  # histogram column, inches
    MW = (FW - HW) / (1 + 0.5 * H / W)
    MH = MW * H / W
    PS = MH / 2
    fig = plt.figure(figsize=(FW, MH))
    a = float(arc[y, x])
    for j, (v, name) in enumerate(((np.where(vis, g2(C(X[i])), np.nan), "standard"), (np.where(vis, C(P[i]), np.nan), "blind patch"))):
        ax = fig.add_axes([0, 1 - (j + 1) * PS / MH, (PS - 0.03) / FW, (PS - 0.03) / MH])
        fp.pat(ax, v, cen)
        fp.tag(ax, name, dx=0.1 if j == 0 else 0.0, color=("w", PINK)[j])
        if j == 0:
            fp.letter(ax, "a")
            fp.bar(ax, cen - RMAX + 14, cen + RMAX - 6, 1.0 / CAL_SCAN, "1 nm$^{-1}$")
        fp.point(ax, cen, ds.r110, a + 180, "(110)", gap=11, length=17, inside=True)
        fp.point(ax, cen, ds.r200, a, "(200)", gap=10, length=15)
    ax = fig.add_axes([PS / FW, 0, (MW - 0.0) / FW, 1])
    ax.imshow(f4.rgb(d110), interpolation="nearest")
    fp.clean(ax)
    f4.maptag(ax, "b", "direction from (110)")
    f4.scale(ax)
    fp.direction_key(ax)
    ax.add_patch(plt.Rectangle((x - 1.5, y - 1.5), 3, 3, fill=False, ec="k", lw=1.6))
    Rz = np.load(paths.out("ratio_scan1.npz"))
    ax = fig.add_axes([(PS + MW + 0.42) / FW, (MH - 2.0) / 2 / MH + 0.12, (HW - 0.52) / FW, 2.0 / MH])
    bins = np.linspace(0, 2, 41)
    v = Rz["blind_patch"][np.isfinite(Rz["blind_patch"])]
    h, _ = np.histogram(v, bins)
    hh = h / h.max()
    ax.fill_between(np.repeat(bins, 2)[1:-1], np.repeat(hh, 2), color=RED, alpha=0.18, lw=0)
    ax.plot(np.repeat(bins, 2)[1:-1], np.repeat(hh, 2), color=RED, lw=2.0)
    ax.text(0.72, 0.85, "blind"+chr(10)+"patch", color=RED, fontsize=9, fontweight="bold", ha="right", va="center")
    # reference without a network: the ratio of the summed standard frames (all positions that have a ratio)
    r97 = importlib.import_module("97_ratio_scan1")
    F = X[idx]
    k110, k200 = int(round(ds.r110 - ds.rmin)), int(round(ds.r200 - ds.rmin))
    good = np.isfinite(Rz["blind_patch"]).ravel()
    ref = float(r97.arcs(F, arc.ravel(), k110)[good].sum() / r97.arcs(F, arc.ravel(), k200)[good].sum())
    print("ratio: blind patch median %.2f, IQR %.2f | summed standard frames %.2f" % (np.median(v), np.subtract(*np.percentile(v, [75, 25])), ref))
    ax.axvline(ref, color=DARK, lw=1.4, ls=(0, (4, 3)))
    ax.text(ref + 0.3, 0.6, "all patterns" + chr(10) + "summed," + chr(10) + "standard", color=DARK, fontsize=8, fontweight="bold", ha="left", va="center")
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 1.2)
    ax.set_yticks([])
    ax.set_xticks([0, 1, 2])
    ax.set_xlabel("(110) / (200)" + chr(10) + "intensity ratio")
    ax.set_ylabel("positions", labelpad=2)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(-0.12, 1.02, "c", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="right", va="bottom")
    save(fig, paths.out("figures", "fig4_110_opt1"))
    save(fig, paths.out("figures", "figS_110"))  # the version kept for the SI

    # ================= option 2
    Rz = np.load(paths.out("ratio_scan1.npz"))
    MW = 3.55
    MH = MW * H / W
    fig = plt.figure(figsize=(FW, MH))
    ax = fig.add_axes([0, 0, (MW - 0.03) / FW, 1])
    ax.imshow(f4.rgb(d110), interpolation="nearest")
    fp.clean(ax)
    f4.maptag(ax, "a", "direction from (110)")
    f4.scale(ax)
    RW = FW - MW
    ax = fig.add_axes([(MW + 0.75) / FW, 1.75 / MH, (RW - 0.95) / FW, (MH - 1.75 - 0.3) / MH])
    bins = np.linspace(0, 2, 41)
    for key, name, col, xt, yt in (("conventional", "standard", DARK, 1.62, 0.25), ("blind_patch", "blind patch", RED, 1.22, 0.8)):
        v = Rz[key][np.isfinite(Rz[key])]
        h, _ = np.histogram(v, bins)
        hh = h / h.max()
        ax.fill_between(np.repeat(bins, 2)[1:-1], np.repeat(hh, 2), step=None, color=col, alpha=0.18, lw=0)
        ax.plot(np.repeat(bins, 2)[1:-1], np.repeat(hh, 2), color=col, lw=2.2)
        ax.text(xt, yt, name, color=col, fontsize=9.5, fontweight="bold", ha="left", va="center")
    ax.axvline(1.0, color="0.4", lw=0.9, ls=(0, (4, 3)))
    ax.set_xlim(0, 2)
    ax.set_ylim(0, 1.08)
    ax.set_yticks([])
    ax.set_xticks([0, 0.5, 1, 1.5, 2])
    ax.set_xlabel("(110) / (200) intensity ratio")
    ax.set_ylabel("positions")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(-0.18, 1.03, "b", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="right", va="bottom")
    ax = fig.add_axes([(MW + 0.45) / FW, 0.05 / MH, (RW - 0.55) / FW, 1.05 / MH])
    pencils_row(ax)
    ax.text(0.0, 1.0, "c", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="top")
    save(fig, paths.out("figures", "fig4_110_opt2"))


if __name__ == "__main__":
    main()
