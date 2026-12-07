"""Test for figure 5: how much disorder does the measured (200) arc need?
Top row: multislice (abTEM) patterns of one 200 nm layer (sim/abtem_disorder.py) from a perfect crystal to rods
turned at random about their axis and misaligned in the plane by sd = 0, 4, 8, 16, 24 deg.
Bottom row: the measured lower layer at position 3 of the direction figure (single blind-patch frame; average of the
24 neighbouring standard frames), the intensity around the (200) ring (folded to 180 deg, centred on the arc,
baseline removed, peak = 1), and the arc width (FWHM) against the misalignment, with the measured widths as lines.
Measured widths also as the median over the single blind-patch frames of the lower layer.
-> outputs/figures/explore_disorder          usage: python scripts/fig5_disorder_test.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import fig_paper as fp
from denoise4dstem import sim
from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import dataset, load_paths
from denoise4dstem.filters import masked_gaussian
from denoise4dstem.geometry import Cart
from denoise4dstem.plotting import save

import matplotlib.pyplot as plt  # noqa: E402

H, W, RMAX = fp.H, fp.W, fp.RMAX
RED, DARK, PINK = fp.RED, fp.DARK, fp.PINK
POS = (26, 40)


def profile(p, k):
    """polar frame -> (200) ring profile folded to 180 deg, centred on the arc, baseline removed, peak 1; x in deg."""
    v = p[k - 5 : k + 6].mean(0)
    n = len(v) // 2
    f = (v[:n] + v[n:]) / 2
    ph = np.angle(np.sum(f * np.exp(-2j * np.pi * np.arange(n) / n)))
    c = (-ph / (2 * np.pi) * n) % n
    x = (np.arange(n) - c + n / 2) % n - n / 2
    o = np.argsort(x)
    x, f = x[o] * 180.0 / n, f[o]
    f = f - np.percentile(f, 10)
    return x, f / f[np.abs(x) < 6].mean()


def gfit(x, f):
    """Gaussian + constant fitted to the folded ring profile -> (amplitude, centre, sigma, offset)."""
    from scipy.optimize import curve_fit

    g = lambda x, a, c, s, o: a * np.exp(-0.5 * ((x - c) / s) ** 2) + o
    try:
        q, _ = curve_fit(g, x, f, p0=(1.0, 0.0, 10.0, 0.0), bounds=([0, -20, 1, -1], [20, 20, 60, 1]))
    except RuntimeError:
        return None
    return q


def fwhm(x, f):
    """full width at half maximum of the arc (deg) from the Gaussian fit (spotty simulated arcs have no clean crossing)."""
    q = gfit(x, f)
    return np.nan if q is None else float(2.3548 * q[2])


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    grid = scan01_index("scan01", ds.W).reshape(H, W)
    X = np.load(paths.out("real_full", "scan01_Flattened.npz"))["X"].astype(np.float32)
    P = np.load(paths.out("real_full", "scan01_Blind_patch.npz"))["X"].astype(np.float32)
    k = int(round(ds.r200 - ds.rmin))
    C = Cart(float(ds.rmin), ds.nr, ds.nth, int(min(ds.rmin + ds.nr - 2, 94)))
    cen = C.r.shape[0] / 2
    vis = (~C.out) & (C.r <= RMAX)
    cart = lambda p: np.where(vis, C(p), np.nan)
    g1 = masked_gaussian(~C.out, 1.0)

    Z = np.load(sim.SIM / "abtem_disorder.npz")
    names = [str(n) for n in Z["names"]]
    model = []
    for D in Z["patterns"]:
        p = sim.polar(D.astype(np.float32))
        model.append(p - np.median(p, axis=1, keepdims=True))
    wsim = [fwhm(*profile(p, k)) for p in model]
    for n, w_ in zip(names, wsim):
        print("simulated %-8s (200) arc FWHM %.1f deg" % (n, w_))

    y, x = POS
    i = grid[y, x]
    nb = grid[y - 2 : y + 3, x - 2 : x + 3].ravel()
    mean24 = X[nb[(nb >= 0) & (nb != i)]].mean(0)
    w_patch, w_std = fwhm(*profile(P[i], k)), fwhm(*profile(mean24, k))
    low = grid[18:, 3:-3].ravel()
    wl = np.array([fwhm(*profile(P[j], k)) for j in low[low >= 0]])
    print("measured: blind patch frame %.1f deg | 24 standard neighbours %.1f deg | blind patch, lower layer median %.1f deg (IQR %.1f-%.1f, n=%d)"
          % (w_patch, w_std, np.nanmedian(wl), *np.nanpercentile(wl, [25, 75]), np.isfinite(wl).sum()))

    FW = 7.2
    PS = FW / 6
    RH = 2.3
    FH = PS + RH
    fig = plt.figure(figsize=(FW, FH))
    labels = ["perfect crystal", "random turn", "+ 4° tilt", "+ 8° tilt", "+ 16° tilt", "+ 24° tilt"]
    for j, p in enumerate(model):
        ax = fig.add_axes([j * PS / FW, 1 - PS / FH, (PS - 0.02) / FW, (PS - 0.02) / FH])
        fp.pat(ax, cart(p), cen)
        fp.tag(ax, labels[j], fs=7.5, dx=0.16 if j == 0 else 0.0)
        if j == 0:
            fp.letter(ax, "a")
    MS = 1.45
    yb = (RH - MS) / 2 / FH
    for j, (p, lab, col) in enumerate(((cart(P[i]), "blind patch", PINK), (np.where(vis, g1(C(mean24)), np.nan), "24 neighbors", "w"))):
        ax = fig.add_axes([j * MS / FW, yb, (MS - 0.02) / FW, (MS - 0.02) / FH])
        fp.pat(ax, p, cen)
        fp.tag(ax, lab, fs=7.5, dx=0.14 if j == 0 else 0.0, color=col)
        if j == 0:
            fp.letter(ax, "b")
    # ---- profiles
    ax = fig.add_axes([(2 * MS + 0.62) / FW, 0.5 / FH, 1.75 / FW, (RH - 0.5 - 0.3) / FH])
    cols = plt.get_cmap("viridis")(np.linspace(0.0, 0.9, len(model)))
    xx = np.linspace(-60, 60, 241)
    for p, c in list(zip(model, cols))[1:]:  # simulated: the Gaussian fits (the arcs of six columns are spotty, panel a)
        q = gfit(*profile(p, k))
        ax.plot(xx, np.exp(-0.5 * ((xx - q[1]) / q[2]) ** 2), color=c, lw=1.6)
    for p, c in ((mean24, DARK), (P[i], RED)):  # measured: data, scaled and shifted by their fit
        x_, f_ = profile(p, k)
        q = gfit(x_, f_)
        ax.plot(x_ - q[1], (f_ - q[3]) / q[0], color=c, lw=2.2)
    ax.set_xlim(-60, 60)
    ax.set_ylim(-0.1, 1.25)
    ax.set_xticks([-60, -30, 0, 30, 60])
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("angle along the (200) ring [°]")
    ax.set_ylabel("intensity (peak = 1)", labelpad=2)
    ax.text(-0.3, 1.04, "c", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="center")
    # ---- width against misalignment
    ax2 = fig.add_axes([(2 * MS + 0.62 + 1.75 + 0.72) / FW, 0.5 / FH, (FW - 2 * MS - 0.62 - 1.75 - 0.72 - 0.1) / FW, (RH - 0.5 - 0.3) / FH])
    sds = [0, 4, 8, 16, 24]
    ax2.scatter(sds, wsim[1:], c=cols[1:], s=45, zorder=3)
    ax2.plot(sds, wsim[1:], color="0.5", lw=1.2, zorder=2)
    ax2.axhline(w_patch, color=RED, lw=2.0)
    ax2.axhline(w_std, color=DARK, lw=2.0)
    ax2.set_xticks(sds)
    ax2.set_xlim(-2, 26)
    ax2.set_ylim(0, None)
    ax2.set_xlabel("fibril tilt spread [°]")
    ax2.set_ylabel("arc width, FWHM [°]", labelpad=2)
    ax2.text(-0.42, 1.04, "d", transform=ax2.transAxes, fontsize=13, fontweight="bold", ha="left", va="center")
    for a_ in (ax, ax2):
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    save(fig, paths.out("figures", "explore_disorder"))
    save(fig, paths.out("figures", "figS_disorder"))  # the version kept for the SI


if __name__ == "__main__":
    main()
