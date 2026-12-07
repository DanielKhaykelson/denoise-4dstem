"""Main-text figures 2-4, large-panel style (few big panels, labels inside the images, map first then patterns).
  fig2_frames     single frames of scan 1: raw / standard / average of 24 neighbors / blind patch, two positions
  fig3_dose       one position through the dose series (scans 1, 2, 4, 6), standard and blind patch, and the curve.
                  The position is the one whose blind-patch (200) arcs are strongest in scan 6 (a survivor, chosen
                  on purpose; the curve gives the statistics over all frames).
  fig4_direction  fibril-direction map (blind patch), frames across the layer interface, the overlap zone, and
                  scan 1 against scan 2
Inputs: outputs/real_full, outputs/real_maps.npz, outputs/py4dstem/series, outputs/py4dstem_series.json,
        outputs/direction_interface.npz, outputs/ratio_scan1.npz
usage: python scripts/fig_paper.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import h5py
import numpy as np
from matplotlib import patheffects
from scipy.ndimage import gaussian_filter
from matplotlib.patches import ConnectionPatch, Rectangle

from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import CAL_SCAN, DOSE_SCANS, STEP_SCAN_NM, dataset, load_paths
from denoise4dstem.filters import masked_gaussian
from denoise4dstem.geometry import Cart
from denoise4dstem.noise import DoseFile
from denoise4dstem.plotting import apply, orient_rgb, save

apply()
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402

mpl.rcParams.update(
    {
        "font.size": 9,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "axes.linewidth": 0.9,
        "xtick.major.width": 0.9,
        "ytick.major.width": 0.9,
        "xtick.major.size": 3.5,
        "ytick.major.size": 3.5,
    }
)

H, W, RMAX = 50, 48, 92
SHIFTS = [(0, 0), (0, -1), (0, 0), (-1, 1), (0, 0), (0, 4)]
RED, DARK, SKY, PINK = "#c0392b", "0.2", "#3a8fd0", "#ffb3a7"
BOX = dict(fc="k", ec="none", alpha=0.6, pad=2.0)
WBOX = dict(fc="w", ec="none", alpha=0.8, pad=2.0)


def letter(ax, s, color="w"):
    ax.text(0.035, 0.965, s, transform=ax.transAxes, fontsize=13, fontweight="bold", color=color, ha="left", va="top")


def tag(ax, s, loc="tl", fs=9, color="w", dx=0.0):
    x, ha = (0.965, "right") if loc[1] == "r" else (0.035 + dx, "left")
    y, va = (0.965, "top") if loc[0] == "t" else (0.035, "bottom")
    ax.text(x, y, s, transform=ax.transAxes, fontsize=fs, fontweight="bold", color=color, ha=ha, va=va, bbox=BOX)


def wtag(ax, s, dx=0.13, fs=9):
    ax.text(0.035 + dx, 0.962, s, transform=ax.transAxes, fontsize=fs, fontweight="bold", va="top", bbox=WBOX)


def bar(ax, x0, y0, length, text, color="w", fs=8.5, lw=3.0):
    ax.plot([x0, x0 + length], [y0, y0], color=color, lw=lw, solid_capstyle="butt")
    ax.text(x0 + length / 2, y0 - 3, text, color=color, fontsize=fs, fontweight="bold", ha="center", va="bottom")


def direction_key(ax, rect=(0.80, 0.03, 0.17, 0.17)):
    """Key of the direction maps: a ring on which every point has the colour of the fibril direction that points to it
    from the centre (map colours: hue of arc azimuth + 90 deg; arc azimuth t <-> fibril along row -sin t, column cos t)."""
    from denoise4dstem.plotting import orient_rgb as _rgb

    n = 121
    dy, dx = np.mgrid[:n, :n] - (n - 1) / 2
    r = np.hypot(dy, dx) / ((n - 1) / 2)
    t = np.degrees(np.arctan2(-dy, dx))
    img = np.ones((n, n, 4))
    img[..., :3] = _rgb(((t + 90) % 180).ravel()).reshape(n, n, -1)[..., :3]
    img[..., 3] = ((r <= 0.92) & (r >= 0.45)).astype(float)
    a = ax.inset_axes(rect)
    a.add_patch(plt.Circle(((n - 1) / 2, (n - 1) / 2), (n - 1) / 2, fc="w", ec="none", alpha=0.9, zorder=0))
    a.imshow(img, interpolation="bilinear", zorder=2)
    a.set_xlim(-1, n)
    a.set_ylim(n, -1)
    a.axis("off")
    return a


def clean(ax):
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def pat(ax, v, c, interp="bilinear"):
    cm = plt.get_cmap("magma").copy()
    cm.set_bad("k")
    fin = np.isfinite(v)
    ax.imshow(v, cmap=cm, vmin=np.percentile(v[fin], 1), vmax=np.percentile(v[fin], 99.7), interpolation=interp)
    ax.set_xlim(c - RMAX - 2, c + RMAX + 2)
    ax.set_ylim(c + RMAX + 2, c - RMAX - 2)
    clean(ax)


def point(ax, c, r, az, text=None, color="w", gap=9, length=17, inside=False):
    """arrow at the arc at radius r and polar azimuth az (deg; row = cos, column = sin), from outside or from the hole."""
    t = np.deg2rad(az)
    uy, ux = np.cos(t), np.sin(t)
    tip, tail = (r - gap, r - gap - length) if inside else (r + gap, r + gap + length)
    ax.annotate(
        "",
        xy=(c + tip * ux, c + tip * uy),
        xytext=(c + tail * ux, c + tail * uy),
        arrowprops=dict(arrowstyle="-|>", color=color, lw=1.6, mutation_scale=11, shrinkA=0, shrinkB=0),
    )
    kw = dict(color=color, fontsize=8.5, fontweight="bold", ha="right" if ux > 0 else "left")
    if text and inside:
        ax.text(c + (tail - 3) * ux, c + (tail - 3) * uy, text, va="center", **kw)
    elif text:
        ax.text(c + (tail + 2) * ux, c + (tail + 2) * uy, text, va="top" if uy > 0 else "bottom", **kw)


def dd(a, b):
    d = np.abs(a - b) % 180
    return np.minimum(d, 180 - d)


def survivor(paths, arc):
    """scan-1 position (in the lower layer, away from the edges) whose blind-patch (200) arcs are strongest in scan 6:
    mean of the ring band in a +-20 deg window on the arcs minus the same window 90 deg away."""
    s = DOSE_SCANS[-1]
    ds = dataset(s)
    idx = scan01_index(s, ds.W)
    X = np.load(paths.out("real_full", "%s_Blind_patch.npz" % s))["X"].astype(np.float32)
    k = int(round(ds.r200 - ds.rmin))
    p = X[:, k - 5 : k + 6].mean(1)
    n = p.shape[-1]
    p = 0.5 * (p[:, : n // 2] + p[:, n // 2 :])
    th = np.arange(n // 2) * (360.0 / n)
    sy, sx = SHIFTS[-1]
    best, where = -np.inf, None
    for y in range(16, 44):
        for x in range(6, 40):
            fr = idx[(y + sy) * W + x + sx]
            if fr < 0:
                continue
            d = np.abs((th - arc[y, x] + 90) % 180 - 90)
            v = p[fr][d <= 20].mean() - p[fr][d >= 70].mean()
            if v > best:
                best, where = v, (y, x)
    return where


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    grid = scan01_index("scan01", ds.W).reshape(H, W)
    X = np.load(paths.out("real_full", "scan01_Flattened.npz"))["X"].astype(np.float32)
    P = np.load(paths.out("real_full", "scan01_Blind_patch.npz"))["X"].astype(np.float32)
    C = Cart(float(ds.rmin), ds.nr, ds.nth, int(min(ds.rmin + ds.nr - 2, 94)))
    cen = C.r.shape[0] / 2
    vis = (~C.out) & (C.r <= RMAX)
    g2, g1 = masked_gaussian(~C.out, 2.0), masked_gaussian(~C.out, 1.0)
    arc = np.load(paths.out("ratio_scan1.npz"))["arc"]
    inv_nm = 1.0 / CAL_SCAN  # px per nm^-1

    def cart(p, g=None):
        return np.where(vis, C(p) if g is None else g(C(p)), np.nan)

    def neighbours(y, x):
        nb = grid[y - 2 : y + 3, x - 2 : x + 3].ravel()
        return X[nb[(nb >= 0) & (nb != grid[y, x])]].mean(0)

    # ================= figure 2: single frames
    pos = ((23, 38), (36, 12))
    D = DoseFile(paths.clean_h5(ds), ds)
    fig, axs = plt.subplots(2, 4, figsize=(7.2, 3.62))
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0, wspace=0.015, hspace=0.015)
    names = ("raw counts", "standard", "24 neighbors", "blind patch")
    with h5py.File(D.path, "r") as f:
        for k, (y, x) in enumerate(pos):
            i = grid[y, x]
            raw = D.frame(f, i).astype(np.float32)
            n = raw.shape[0] // 2
            yy, xx = np.mgrid[-n:n, -n:n]
            rr = np.hypot(yy + 0.5, xx + 0.5)
            pat(axs[k, 0], np.where((rr >= ds.rmin) & (rr <= RMAX), raw, np.nan), n, "nearest")
            pat(axs[k, 1], cart(X[i], g2), cen)
            pat(axs[k, 2], cart(neighbours(y, x), g1), cen)
            pat(axs[k, 3], cart(P[i]), cen)
            if k == 0:
                for j, t in enumerate(names):
                    letter(axs[0, j], "abcd"[j])
                    tag(axs[0, j], t, dx=0.11, color=(PINK if j == 3 else "w"))
                bar(axs[0, 0], n + RMAX - 16 - inv_nm, n + RMAX - 6, inv_nm, "1 nm$^{-1}$")
                a = float(arc[y, x])
                point(axs[0, 3], cen, ds.r200, a, "(200)", gap=10, length=14)
                point(axs[0, 3], cen, ds.r110, a + 180, "(110)", gap=11, length=16, inside=True)
            tag(axs[k, 0], "position %d" % (k + 1), loc="bl", fs=8.5)
    save(fig, paths.out("figures", "fig2_frames"))

    # ================= figure 3: dose series
    root = Path(paths.out("py4dstem", "mask.npy")).parent / "series"
    spot, show = survivor(paths, arc), (0, 1, 3, 5)
    print("dose-series position", spot)
    fig = plt.figure(figsize=(7.2, 5.75))
    gs = fig.add_gridspec(2, 4, left=0, right=1, top=1, bottom=0.372, wspace=0.015, hspace=0.015)
    for i, (m, lab, g) in enumerate((("Flattened", "standard", g2), ("Blind_patch", "blind patch", None))):
        for j, k in enumerate(show):
            cube = np.load(root / ("%s_%s.npy" % (DOSE_SCANS[k], m)), mmap_mode="r")
            im = np.array(cube[spot[0] + SHIFTS[k][0], spot[1] + SHIFTS[k][1]], np.float32)
            ax = fig.add_subplot(gs[i, j])
            pat(ax, np.where(vis, im if g is None else g(im), np.nan), cen)
            if j == 0:
                letter(ax, "ab"[i])
                tag(ax, lab, dx=0.11, color=(PINK if i == 1 else "w"))
            tag(ax, "scan %d" % (k + 1), loc="br", fs=9)
    res = json.load(open(paths.out("py4dstem_series.json")))
    ax = fig.add_axes([0.22, 0.075, 0.52, 0.255])
    for key, name, col, mk, dy in (
        ("standard", "standard", DARK, "o", 0),
        ("blind patch", "blind patch", RED, "o", 0),
    ):
        v = res[key]["correct"]
        ax.plot(range(1, 7), v, color=col, marker=mk, ms=6, lw=2.2, clip_on=False)
        ax.text(6.18, v[-1] + dy, name, color=col, fontsize=9.5, fontweight="bold", va="center", ha="left")
    ax.set_xticks(range(1, 7))
    ax.set_xlim(0.8, 6.1)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("scan number (accumulated dose)")
    ax.set_ylabel("patterns with the" + chr(10) + "correct peak pair [%]")
    ax.text(-0.2, 1.0, "c", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="right", va="center")
    save(fig, paths.out("figures", "fig3_dose"))

    # ================= figure 4: fibril direction and the layer interface (blind patch only)
    Z = np.load(paths.out("real_maps.npz"))

    def az(s, m):
        return Z["%s|%s|az" % (s, m)].astype(float)

    bp = az("scan01", "Blind patch")
    I = np.load(paths.out("direction_interface.npz"))
    both = I["scan01|Blind_patch|both"]
    col = 40
    zone = np.flatnonzero(both[:, col])
    rows = (3, int(zone[len(zone) // 2]), 26)

    MW = (7.2 - 0.07) / (1 + (H / W) / 3)  # map width, inches: map + one column of three frames fill the width
    MH = MW * H / W
    FW, FH = 7.2, MH
    fx, fy = 1 / FW, 1 / FH  # inches -> figure fraction
    fig = plt.figure(figsize=(FW, FH))
    axm = fig.add_axes([0, 0, MW * fx, 1])
    axm.imshow(orient_rgb((np.nan_to_num(bp).ravel() + 90) % 180).reshape(H, W, -1)[..., :3], interpolation="nearest")
    yy, xx = np.mgrid[1:H:3, 1:W:3]
    t = np.deg2rad(bp[yy, xx])
    vy, vx = -np.sin(t), np.cos(t)  # fibril direction: perpendicular to the (200) arcs (row = cos, column = sin)
    axm.plot(
        np.stack([xx - 1.1 * vx, xx + 1.1 * vx]).reshape(2, -1),
        np.stack([yy - 1.1 * vy, yy + 1.1 * vy]).reshape(2, -1),
        color="k",
        lw=1.1,
        solid_capstyle="round",
    )
    axm.set_xlim(-0.5, W - 0.5)
    axm.set_ylim(H - 0.5, -0.5)
    clean(axm)
    axm.text(0.03, 0.97, "a", transform=axm.transAxes, fontsize=13, fontweight="bold", ha="left", va="top", bbox=WBOX, zorder=7)
    # zone where single frames show both layers: contour of the smoothed density of those frames
    dens = gaussian_filter(both.astype(float), 1.5)
    cs = axm.contour(dens, levels=[0.3], colors="k", linewidths=2.2, zorder=4)
    cs.set_path_effects([patheffects.Stroke(linewidth=3.6, foreground="w"), patheffects.Normal()])
    # caption: inside the black line single frames show both layers
    L = 500 / STEP_SCAN_NM
    axm.add_patch(Rectangle((1.2, H - 6.6), L + 2.4, 4.9, fc="k", ec="none", alpha=0.6))
    axm.plot([2.4, 2.4 + L], [H - 3, H - 3], color="w", lw=3, solid_capstyle="butt")
    axm.text(2.4 + L / 2, H - 3.6, "500 nm", color="w", fontsize=8.5, fontweight="bold", ha="center", va="bottom")
    for k, r_ in enumerate(rows):
        axm.add_patch(Rectangle((col - 0.5, r_ - 0.5), 1, 1, fill=False, ec="k", lw=1.4, zorder=6))
        axm.text(col - 1.6, r_, str(k + 1), fontsize=10, fontweight="bold", ha="right", va="center", bbox=dict(fc="w", ec="none", alpha=0.85, pad=1.5))
    direction_key(axm, rect=(0.84, 0.02, 0.14, 0.14 * W / H))
    # frames across the interface
    PS = MH / 3
    x1 = MW + 0.07
    labels = ("upper layer", "both layers", "lower layer")
    for k, r_ in enumerate(rows):
        ax = fig.add_axes([x1 * fx, 1 - (k + 1) * PS * fy, (PS - 0.02) * fx, (PS - 0.02) * fy])
        pat(ax, cart(P[grid[r_, col]]), cen)
        if k == 0:
            letter(ax, "b")
        tag(ax, "%d  %s" % (k + 1, labels[k]), loc="tl", fs=8.5, dx=0.12 if k == 0 else 0.0)
        fig.add_artist(ConnectionPatch((col + 0.5, r_), (0, 0.5), "data", "axes fraction", axesA=axm, axesB=ax, color="k", lw=0.9, ls=(0, (4, 3))))
        if k == 1:
            for a_, c_ in ((154.0, "w"), (54.0, "#7fd6ff")):
                point(ax, cen, ds.r200, a_, color=c_, gap=12, length=16)
                point(ax, cen, ds.r200, a_ + 180, color=c_, gap=12, length=16)
        else:  # single layer: both reflections are in the single pattern
            a_ = float(bp[r_, col])
            flip = 180.0 if k == 0 else 0.0  # keep the labels clear of the tag of the panel
            point(ax, cen, ds.r200, a_ + flip, "(200)", gap=10, length=14)
            point(ax, cen, ds.r110, a_ + flip + 180, "(110)", gap=11, length=16, inside=True)
        if k == 2:
            bar(ax, cen - RMAX + 12, cen + RMAX - 5, inv_nm, "1 nm$^{-1}$")
    # scan 1 against scan 2: numbers in the text, figure in the SI (scripts/figS_direction_repeat.py)
    save(fig, paths.out("figures", "fig4_direction"))


if __name__ == "__main__":
    main()
