"""Figure 1: overview.  What is measured, what we want, and why self-supervised denoising is not straightforward here.

a  4D-STEM of a cell-wall section: one diffraction pattern per probe position.
b  The goal: a cellulose orientation map (scan 1, blind patch; hue = cellulose direction, depth = (200) strength).
c  One pattern of scan 1 as recorded (raw counts) and after denoising (blind patch), same position.
d  Noise2Noise from two scans: the specimen changes between scans (beam damage) and the dose doubles.
e  Noise2Noise from a binomial split of one frame: with charge sharing one electron gives counts in several pixels,
   which end up in both halves.
f  The blind patch: each pixel is predicted from the rest of the frame with a patch around it hidden; the patch covers
   the pixels that can share its electrons.
Inputs: outputs/paper_scan01.npz, the scan-1 halves and outputs/real_full/scan01_Blind_patch.npz.
-> outputs/figures/fig_overview            usage: python scripts/fig_overview.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from matplotlib.patches import FancyArrowPatch, Polygon, Rectangle

from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import STEP_SCAN_NM, dataset, load_paths
from denoise4dstem.data import load_halves
from denoise4dstem.filters import masked_gaussian
from denoise4dstem.geometry import Cart
from denoise4dstem.plotting import ORANGE, apply, framed, orient_rgb, panel, save, scalebar

apply()
import matplotlib.pyplot as plt  # noqa: E402

POS = 2048  # scan-1 position shown in c (medium (200) arcs)
RMAX = 92
A_COL, B_COL = "#e07b28", "#3b7dd8"  # half A, half B
FS = 6.5


def arrow(ax, p0, p1, **kw):
    """Plain arrow in data coordinates."""
    ax.add_patch(
        FancyArrowPatch(p0, p1, arrowstyle="-|>", mutation_scale=8, lw=0.8, color=kw.pop("color", "0.2"), **kw)
    )


def toy_pattern(strength=1.0, n=121, seed=0, noise=True):
    """Schematic fibre pattern: two pairs of equatorial arcs on a diffuse background, optionally with counting noise."""
    yy, xx = np.mgrid[:n, :n] - n / 2 + 0.5
    r, th = np.hypot(yy, xx), np.arctan2(yy, xx)
    arcs = sum(np.exp(-((r - r0) ** 2) / 6) * np.cos(th - 0.5) ** 12 for r0 in (30, 44))
    lam = 1.5 * np.exp(-r / 40) + 2.5 * strength * arcs
    v = np.random.default_rng(seed).poisson(4 * lam) / 4 if noise else lam
    v = v.astype(float)
    v[(r < 18) | (r > 56)] = np.nan
    return v


def show_toy(ax, v, title=None):
    cm = plt.get_cmap("magma").copy()
    cm.set_bad("white")
    ax.imshow(v, cmap=cm, vmin=0, vmax=np.nanpercentile(v, 99.5), interpolation="bilinear")
    framed(ax, lw=0.4)
    if title:
        ax.set_title(title, fontsize=FS, pad=2)


def acquisition(a):
    """Panel a: probe, section, detector."""
    a.set_xlim(0, 10)
    a.set_ylim(0, 10)
    a.axis("off")
    a.add_patch(Polygon([[1.0, 6.0], [7.0, 6.0], [8.6, 7.5], [2.6, 7.5]], closed=True, fc="#e9dfc9", ec="0.3", lw=0.6))
    for k in range(9):
        x0 = 1.4 + k * 0.62
        a.plot([x0, x0 + 1.3], [6.15, 7.35], color="#8a6d3b", lw=0.8, alpha=0.8)
    a.text(8.0, 8.1, "cell-wall\nsection", fontsize=FS, va="center")
    a.add_patch(Polygon([[4.75, 9.9], [5.15, 9.9], [4.95, 6.8]], closed=True, fc="#9ec9f0", ec="none"))
    a.text(5.4, 9.5, "focused probe\n(~8 nm)", fontsize=FS, va="top")
    arrow(a, (1.6, 8.6), (3.4, 8.6))
    a.text(1.6, 8.8, "scan x, y", fontsize=FS)
    a.add_patch(Polygon([[3.2, 6.6], [6.7, 6.6], [8.0, 1.6], [1.9, 1.6]], closed=True, fc="#d9e8f7", ec="none", alpha=0.6))
    a.add_patch(Polygon([[0.6, 0.4], [7.8, 0.4], [9.2, 2.2], [2.0, 2.2]], closed=True, fc="0.86", ec="0.35", lw=0.6))
    a.text(5.0, 4.0, "a diffraction pattern\nat every position", fontsize=FS, ha="center", va="center")
    a.text(4.9, 1.3, "pixelated detector", fontsize=FS, ha="center", va="center")


def split_cartoon(ax):
    """Panel e: one electron, counts in a 3x3 neighbourhood, dealt to halves A and B."""
    ax.set_xlim(-0.6, 6.6)
    ax.set_ylim(-1.6, 7.4)
    ax.set_aspect("equal")
    ax.axis("off")
    for i in range(7):
        for j in range(7):
            ax.add_patch(Rectangle((i - 0.5, j - 0.5), 1, 1, fc="0.97", ec="0.75", lw=0.4))
    counts = {(3, 3): "A", (2, 3): "B", (4, 3): "A", (3, 4): "B", (3, 2): "B", (2, 2): "A"}
    for (i, j), h in counts.items():
        ax.add_patch(plt.Circle((i, j), 0.3, color=A_COL if h == "A" else B_COL))
    ax.add_patch(Rectangle((1.5, 1.5), 3, 3, fill=False, ec="0.2", lw=0.8, ls=(0, (2, 1.5))))
    ax.text(3, 6.9, "one electron, six counts", fontsize=FS, ha="center", va="center")
    ax.text(0.3, -0.9, "● half A", color=A_COL, fontsize=FS, fontweight="bold", va="center")
    ax.text(5.7, -0.9, "● half B", color=B_COL, fontsize=FS, fontweight="bold", va="center", ha="right")


def patch_cartoon(ax):
    """Panel f: target pixel, hidden 7 x 3 patch, the rest of the frame visible."""
    nx, ny = 11, 9
    ax.set_xlim(-0.5, nx - 0.5)
    ax.set_ylim(-0.5, ny - 0.5)
    ax.set_aspect("equal")
    ax.axis("off")
    v = toy_pattern(1.0, n=ny * 6, seed=3, noise=False)[::6, ::6]
    for i in range(nx):
        for j in range(ny):
            ax.add_patch(Rectangle((i - 0.5, j - 0.5), 1, 1, fc="#f3e6f0", ec="0.75", lw=0.4))
    cx, cy = 5, 4
    ax.add_patch(Rectangle((cx - 1.5, cy - 3.5), 3, 7, fc="0.45", ec="0.15", lw=0.8))
    ax.add_patch(Rectangle((cx - 0.5, cy - 0.5), 1, 1, fc="#c8102e", ec="0.15", lw=0.8))
    ax.text(cx + 1.75, cy + 3.4, "hidden patch\n(7 × 3 bins)", fontsize=FS, ha="left", va="top", bbox=dict(fc="w", ec="none", pad=0.5))
    ax.text(cx + 1.75, cy - 2.2, "target\npixel", fontsize=FS, ha="left", va="center", color="#c8102e", bbox=dict(fc="w", ec="none", pad=0.5))
    for x0 in (-0.3, nx - 0.7):
        arrow(ax, (x0, cy), (cx - 0.6 if x0 < cx else cx + 0.6, cy), color="0.1", zorder=5)
    del v


def main() -> None:
    paths = load_paths()
    Z = np.load(paths.out("paper_scan01.npz"))
    H, W = int(Z["H"]), int(Z["W"])
    ds = dataset("scan01")
    C = Cart(float(ds.rmin), ds.nr, ds.nth, int(min(ds.rmin + ds.nr - 2, 94)))
    cen = C.r.shape[0] / 2
    vis = (~C.out) & (C.r <= RMAX)
    lim = (cen - RMAX - 1, cen + RMAX + 1)
    A, B = load_halves(paths, ds)
    k = scan01_index("scan01", ds.W)[POS]
    raw = (A[k] + B[k]).astype(np.float32)
    den = np.load(paths.out("real_full", "scan01_Blind_patch.npz"))["X"][k].astype(np.float32)
    del A, B

    fig = plt.figure(figsize=(7.2, 5.1))
    # ---- top row: the experiment and the goal
    a = fig.add_axes([0.0, 0.50, 0.30, 0.48])
    acquisition(a)
    panel(a, "a", x=0.02, y=0.97)

    b = fig.add_axes([0.33, 0.55, 0.24, 0.38])
    m = Z["z200"].reshape(H, W)
    al = np.clip((m - np.percentile(m, 5)) / (np.percentile(m, 97) - np.percentile(m, 5)), 0, 1)[..., None]
    rgb = orient_rgb((Z["rot200"] + 90) % 180).reshape(H, W, 3) * al + (1 - al)
    b.imshow(rgb, interpolation="nearest")
    framed(b, "0.6")
    scalebar(b, 500 / STEP_SCAN_NM, "500 nm", color="k")
    b.set_title("goal: cellulose orientation map", fontsize=7, pad=3)
    py, px = divmod(POS, W)
    b.add_patch(Rectangle((px - 0.5, py - 0.5), 1, 1, fill=False, ec="k", lw=1.0))
    panel(b, "b", x=-0.08, y=1.08)

    cm = plt.get_cmap("magma").copy()
    cm.set_bad("white")
    for x0, img, s, t in ((0.62, raw, 1.0, "one pattern, as recorded"), (0.82, den, 1.0, "after denoising")):
        c = fig.add_axes([x0, 0.57, 0.17, 0.34])
        v = np.where(vis, masked_gaussian(~C.out, s)(C(img)), np.nan)
        fin = np.isfinite(v)
        c.imshow(v, cmap=cm, vmin=np.percentile(v[fin], 1), vmax=np.percentile(v[fin], 99.7), interpolation="bilinear")
        c.set_xlim(*lim)
        c.set_ylim(lim[1], lim[0])
        framed(c, lw=0.4)
        c.set_title(t, fontsize=7, pad=3)
        if x0 < 0.7:
            panel(c, "c", x=-0.12, y=1.12)
    fig.text(0.805, 0.74, "→", fontsize=12, ha="center", va="center")

    # ---- bottom row: three ways to train a denoiser without clean data
    fig.text(0.5, 0.455, "training a denoiser without clean data", fontsize=7.5, ha="center", fontweight="bold")
    ys, hs = 0.10, 0.28
    # d: two scans
    d1 = fig.add_axes([0.02, ys + 0.03, 0.12, 0.22])
    d2 = fig.add_axes([0.17, ys + 0.03, 0.12, 0.22])
    show_toy(d1, toy_pattern(1.0, seed=1), "scan 1")
    show_toy(d2, toy_pattern(0.45, seed=2), "scan 2")
    fig.text(0.155, ys + 0.14, "→", fontsize=10, ha="center", va="center")
    fig.text(0.155, ys - 0.005, "✗  N2N on two scans: the specimen\nchanges between them (damage)", fontsize=FS,
             ha="center", va="top")
    panel(d1, "d", x=-0.15, y=1.36)
    # e: binomial split
    e = fig.add_axes([0.37, ys, 0.22, hs])
    split_cartoon(e)
    fig.text(0.48, ys - 0.005, "✗  N2N on a binomial split: with charge\nsharing both halves get the same electron",
             fontsize=FS, ha="center", va="top")
    panel(e, "e", x=-0.05, y=1.04)
    # f: blind patch
    f = fig.add_axes([0.68, ys, 0.25, hs])
    patch_cartoon(f)
    fig.text(0.79, ys - 0.005, "✓  blind patch (this work): predict each pixel\nfrom the rest, with its neighbours hidden",
             fontsize=FS, ha="center", va="top")
    panel(f, "f", x=-0.05, y=1.04)
    save(fig, paths.out("figures", "fig_overview"))


if __name__ == "__main__":
    main()
