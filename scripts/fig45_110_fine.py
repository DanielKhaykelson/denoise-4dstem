"""Draft figures 4 and 5.
fig4_110   the inner (110) ring in scan 1.
           a, b  fibril direction from the (110) ring alone, standard and blind patch;
           c     change of that direction between scan 1 and scan 2 (independent exposures), cumulative;
           d, e  (110)/(200) intensity ratio, standard and blind patch (outputs/ratio_scan1.npz);
           f     cartoon: fibrils share one direction but are rotated at random about their own axis.
fig5_fine  fine structure inside the layers: deviation of the direction from the mean of its layer (+-20 deg),
           a standard scan 1, b blind patch scan 1, c blind patch scan 2 (moved onto the scan-1 raster);
           d, e  deviation in scan 2 against scan 1, lower layer, standard and blind patch.
Direction of a ring = phase of the 2nd azimuthal Fourier coefficient of the ring band (r +- 5 px), no filter (fig 4);
figure 5 uses the directions of outputs/real_maps.npz, as the map figure does.
-> outputs/figures/fig4_110, fig5_fine          usage: python scripts/fig45_110_fine.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from matplotlib.patches import Polygon

import fig_paper as fp
from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import STEP_SCAN_NM, dataset, load_paths
from denoise4dstem.plotting import orient_rgb, save

import matplotlib.pyplot as plt  # noqa: E402

H, W = fp.H, fp.W
RED, DARK = fp.RED, fp.DARK
FW = 7.2


def direction(X, ds, r):
    k = int(round(r - ds.rmin))
    c2 = np.fft.rfft(X[:, k - 5 : k + 6].mean(1), axis=-1)[:, 2]
    return (-np.degrees(np.angle(c2)) / 2) % 180


def raster(v, idx, shift=(0, 0)):
    """per-frame values -> scan-1 raster (H, W), NaN where there is no frame."""
    yy, xx = np.mgrid[0:H, 0:W]
    y2, x2 = yy + shift[0], xx + shift[1]
    ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
    fr = np.where(ok, idx[np.clip(y2, 0, H - 1) * W + np.clip(x2, 0, W - 1)], -1)
    return np.where(fr >= 0, v[np.clip(fr, 0, len(v) - 1)], np.nan)


def signed(a, b):
    return (a - b + 90) % 180 - 90


def cmean(a):
    return np.degrees(np.angle(np.nanmean(np.exp(2j * np.deg2rad(a)))) / 2) % 180


def rgb(a):
    out = orient_rgb((np.nan_to_num(a).ravel() + 90) % 180).reshape(H, W, -1)[..., :3]
    out[~np.isfinite(a)] = 1.0
    return out


def maptag(ax, let, s):
    ax.text(0.03, 0.97, let, transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="top", bbox=fp.WBOX, zorder=7)
    ax.text(0.14, 0.965, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="top", bbox=fp.WBOX, zorder=7)


def scale(ax, color="w"):
    L = 500 / STEP_SCAN_NM
    ax.plot([2.5, 2.5 + L], [H - 3, H - 3], color=color, lw=3, solid_capstyle="butt")
    ax.text(2.5 + L / 2, H - 3.8, "500 nm", color=color, fontsize=8.5, fontweight="bold", ha="center", va="bottom")


def pencils(ax):
    """end-on view of fibrils: same axis (towards the reader), each rotated at random about it."""
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 3.6)
    ax.set_aspect("equal")
    ax.axis("off")
    for i, t in enumerate(np.deg2rad([10, 75, 140])):
        c = np.array([0.5, 2.5 - i])
        R = np.array([[np.cos(t), -np.sin(t)], [np.sin(t), np.cos(t)]])
        hexa = np.array([[0.4, 0.0], [0.22, 0.33], [-0.22, 0.33], [-0.4, 0.0], [-0.22, -0.33], [0.22, -0.33]])
        ax.add_patch(Polygon(c + hexa @ R.T, closed=True, fc="#e9dfc9", ec="0.25", lw=1.0))
        for o in (-0.17, 0.0, 0.17):
            seg = np.array([[-0.24, o], [0.24, o]]) @ R.T + c
            ax.plot(seg[:, 0], seg[:, 1], color="#8a6d3b", lw=1.8, solid_capstyle="round")
    ax.text(0.5, 3.3, "fibrils" + chr(10) + "end-on", fontsize=9, fontweight="bold", ha="center", va="center")


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    idx1, idx2 = scan01_index("scan01", ds.W), scan01_index("scan02", dataset("scan02").W)
    load = lambda s, m: np.load(paths.out("real_full", "%s_%s.npz" % (s, m)))["X"].astype(np.float32)

    # ---------- figure 4: (110)
    d110, d110_2, d200, rep = {}, {}, {}, {}
    for m in ("Flattened", "Blind_patch"):
        X1, X2 = load("scan01", m), load("scan02", m)
        d110[m] = raster(direction(X1, ds, ds.r110), idx1)
        d200[m] = raster(direction(X1, ds, ds.r200), idx1)
        d110_2[m] = raster(direction(X2, dataset("scan02"), dataset("scan02").r110), idx2, fp.SHIFTS[1])
        rep[m] = fp.dd(d110[m], d110_2[m])
        print("%-12s (110) vs (200) same frame: median %.1f deg | (110) scan 1 vs 2: median %.1f deg" % (m, np.nanmedian(fp.dd(d110[m], d200[m])), np.nanmedian(rep[m])))
    Rz = np.load(paths.out("ratio_scan1.npz"))
    ratio = {"Flattened": Rz["conventional"], "Blind_patch": Rz["blind_patch"]}
    for m, v in ratio.items():
        q = np.nanpercentile(v, [25, 50, 75])
        print("%-12s ratio median %.2f, IQR %.2f" % (m, q[1], q[2] - q[0]))

    RC = 0.95  # right column (cartoon), inches
    MW = (FW - RC) / 2
    MH = MW * H / W
    FH = MH
    fig = plt.figure(figsize=(FW, FH))
    m = "Blind_patch"
    ax = fig.add_axes([0, 0, (MW - 0.03) / FW, 1])
    ax.imshow(rgb(d110[m]), interpolation="nearest")
    fp.clean(ax)
    maptag(ax, "a", "(110) direction")
    scale(ax)
    ax = fig.add_axes([MW / FW, 0, (MW - 0.03) / FW, 1])
    cmr = plt.get_cmap("RdBu_r").copy()
    cmr.set_bad("0.55")  # no value: grey, so that it is not mistaken for a ratio of 1 (white)
    print("ratio map: %d positions without a value" % np.isnan(ratio[m]).sum())
    im = ax.imshow(np.ma.masked_invalid(ratio[m]), cmap=cmr, vmin=0.5, vmax=1.5, interpolation="nearest")
    fp.clean(ax)
    maptag(ax, "b", "(110) / (200)")
    cax = ax.inset_axes([0.06, 0.07, 0.42, 0.04])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal", ticks=[0.5, 1.0, 1.5])
    cb.ax.tick_params(labelsize=8.5, length=2, pad=1)
    cb.outline.set_linewidth(0.6)
    ax = fig.add_axes([(2 * MW + 0.05) / FW, 0.5 / FH, (RC - 0.07) / FW, (FH - 1.0) / FH])
    pencils(ax)
    ax.text(0.0, 1.02, "c", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom")
    save(fig, paths.out("figures", "fig4_110"))

    # ---------- SI: the (110) direction repeats in scan 2 (numbers quoted in the main text)
    SW = 2.35
    SH = SW * H / W
    fig = plt.figure(figsize=(FW, SH))
    for j, v in enumerate((d110[m], d110_2[m])):
        ax = fig.add_axes([j * SW / FW, 0, (SW - 0.03) / FW, 1])
        ax.imshow(rgb(v), interpolation="nearest")
        fp.clean(ax)
        maptag(ax, "ab"[j], "(110), scan %d" % (j + 1))
        if j == 0:
            scale(ax)
            fp.direction_key(ax)
    ax = fig.add_axes([(2 * SW + 0.62) / FW, 0.5 / SH, (FW - 2 * SW - 0.72) / FW, (SH - 0.5 - 0.25) / SH])
    for mm, name, col, yt in (("Flattened", "standard", DARK, 14), ("Blind_patch", "blind patch", RED, 30)):
        v = np.sort(rep[mm][np.isfinite(rep[mm])])
        med = float(np.median(v))
        ax.plot(v, 100 * np.arange(1, len(v) + 1) / len(v), color=col, lw=2.4)
        ax.plot([med, med], [0, 50], color=col, lw=1.0, ls=(0, (4, 3)))
        ax.text(29.5, yt, "%s  %.1f°" % (name, med), color=col, fontsize=9, fontweight="bold", ha="right", va="center")
    ax.plot([0, float(np.nanmedian(rep["Flattened"]))], [50, 50], color="0.5", lw=0.8, ls=(0, (4, 3)))
    ax.set_xlim(0, 30)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 10, 20, 30])
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("(110) direction difference," + chr(10) + "scan 1 vs scan 2 [°]")
    ax.set_ylabel("positions within" + chr(10) + "that difference [%]", labelpad=1)
    ax.text(0.05, 1.0, "c", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="center")
    ax.xaxis.label.set_size(9); ax.yaxis.label.set_size(9); ax.tick_params(labelsize=9)
    save(fig, paths.out("figures", "figS_110_repeat"))

    # ---------- figure 5: fine structure inside the layers
    Z = np.load(paths.out("real_maps.npz"))
    az = lambda s, m: Z["%s|%s|az" % (s, m)].astype(float)

    def shifted(a, shift):
        sy, sx = shift
        out = np.full((H, W), np.nan)
        ya, yb = slice(max(0, -sy), min(H, H - sy)), slice(max(0, sy), min(H, H + sy))
        xa, xb = slice(max(0, -sx), min(W, W - sx)), slice(max(0, sx), min(W, W + sx))
        out[ya, xa] = a[yb, xb]
        return out

    bp = az("scan01", "Blind patch")
    bulk, top = cmean(bp[20:40]), cmean(bp[0:3])
    for _ in range(3):
        is_top = fp.dd(bp, top) < fp.dd(bp, bulk)
        top, bulk = cmean(bp[is_top]), cmean(bp[~is_top])
    dev = lambda a: np.where(is_top, signed(a, top), signed(a, bulk))
    maps = (
        ("standard, scan 1", dev(az("scan01", "Flattened"))),
        ("blind patch, scan 1", dev(bp)),
        ("blind patch, scan 2", dev(shifted(az("scan02", "Blind patch"), fp.SHIFTS[1]))),
    )
    CB = 0.55
    MW = (FW - CB) / 3
    MH = MW * H / W
    SH = 2.35
    FH = MH + SH
    fig = plt.figure(figsize=(FW, FH))
    for j, (lab, v) in enumerate(maps):
        ax = fig.add_axes([j * MW / FW, 1 - MH / FH, (MW - 0.03) / FW, (MH - 0.03) / FH])
        im = ax.imshow(v, cmap="RdBu_r", vmin=-20, vmax=20, interpolation="nearest")
        fp.clean(ax)
        maptag(ax, "abc"[j], lab)
        if j == 0:
            scale(ax, "k")
    cax = fig.add_axes([(3 * MW + 0.05) / FW, 1 - (MH - 0.3) / FH, 0.12 / FW, (MH - 0.6) / FH])
    cb = fig.colorbar(im, cax=cax, ticks=[-20, -10, 0, 10, 20])
    cb.ax.tick_params(labelsize=8.5, length=2.5)
    cb.set_label("deviation from layer mean [°]", fontsize=9)
    lower = ~is_top
    lower[:16] = False  # stay clear of the interface
    S = 1.55
    for j, (m, name, col) in enumerate((("Flattened", "standard", DARK), ("Blind patch", "blind patch", RED))):
        a1, a2 = dev(az("scan01", m)), dev(shifted(az("scan02", m), fp.SHIFTS[1]))
        ok = lower & np.isfinite(a1) & np.isfinite(a2)
        r = np.corrcoef(a1[ok], a2[ok])[0, 1]
        print("%-12s deviation scan 1 vs scan 2 (lower layer, n = %d): r = %.2f" % (name, ok.sum(), r))
        ax = fig.add_axes([(1.35 + j * 2.75) / FW, 0.52 / FH, S / FW, S / FH])
        ax.plot(a1[ok], a2[ok], ".", color=col, ms=2.5, alpha=0.5, rasterized=True)
        ax.plot([-25, 25], [-25, 25], color="0.5", lw=0.8, ls=(0, (4, 3)))
        ax.set_xlim(-25, 25)
        ax.set_ylim(-25, 25)
        ax.set_xticks([-20, 0, 20])
        ax.set_yticks([-20, 0, 20])
        ax.set_xlabel("deviation, scan 1 [°]")
        ax.set_ylabel("deviation, scan 2 [°]", labelpad=0)
        ax.text(0.05, 0.95, "%s" % name, transform=ax.transAxes, color=col, fontsize=9, fontweight="bold", va="top")
        ax.text(0.95, 0.06, "r = %.2f" % r, transform=ax.transAxes, color=col, fontsize=9, fontweight="bold", ha="right")
        ax.text(-0.38, 1.02, "de"[j], transform=ax.transAxes, fontsize=13, fontweight="bold", ha="right", va="center")
    save(fig, paths.out("figures", "fig5_fine"))


if __name__ == "__main__":
    main()
