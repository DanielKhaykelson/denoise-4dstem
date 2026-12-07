"""Draft figure 4: what the dose does.
a  fibril-direction maps at scans 1, 3 and 6 (moved onto the scan-1 raster): standard frames (top row) and
   blind-patch frames (second row).
b  diffraction of the lower layer at the same scans: standard frames averaged over the lower-layer positions that
   exist in all six scans, one colour scale for the three patterns.
c  arc strength of the (200) ring, median over the positions, relative to scan 1 (standard frames: the median over
   2000 positions is a linear measurement and needs no network).
d  change of the fibril direction against scan 1 of the same method, median over the positions, standard and blind
   patch; unrelated directions would give 45 deg (off the axis, stated in the panel).
Checked and NOT shown: a per-position fading-rate map does not reproduce (slope from scans 1, 3, 5 against scans
2, 4, 6: r = 0.11 standard, 0.14 blind patch).
-> outputs/figures/fig4_damage          usage: python scripts/fig4_damage.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import fig_paper as fp
from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import CAL_SCAN, DOSE_SCANS, STEP_SCAN_NM, dataset, load_paths
from denoise4dstem.geometry import Cart
from denoise4dstem.plotting import orient_rgb, save

import matplotlib.pyplot as plt  # noqa: E402

H, W, SHIFTS, RMAX = fp.H, fp.W, fp.SHIFTS, fp.RMAX
RED, DARK, PINK = fp.RED, fp.DARK, fp.PINK
SHOW = (0, 2, 5)


def moved(a, k, fill=np.nan):
    """raster of scan k moved onto the scan-1 raster."""
    sy, sx = SHIFTS[k]
    out = np.full((H, W), fill, dtype=a.dtype)
    ya, yb = slice(max(0, -sy), min(H, H - sy)), slice(max(0, sy), min(H, H + sy))
    xa, xb = slice(max(0, -sx), min(W, W - sx)), slice(max(0, sx), min(W, W + sx))
    out[ya, xa] = a[yb, xb]
    return out


def main() -> None:
    paths = load_paths()
    Z = np.load(paths.out("real_maps.npz"))
    on_scan1 = lambda k, m, q="az": moved(Z["%s|%s|%s" % (DOSE_SCANS[k], m, q)].astype(float), k)

    FW = 7.2
    MW = 1.62  # image column
    MH = MW * H / W
    LW = 3 * MW
    FH = 2 * MH + MW
    fig = plt.figure(figsize=(FW, FH))
    # ---- a: direction maps
    for i, (m, name, col) in enumerate((("Flattened", "standard", "w"), ("Blind patch", "blind patch", PINK))):
        for j, k in enumerate(SHOW):
            a = on_scan1(k, m)
            rgb = orient_rgb((np.nan_to_num(a).ravel() + 90) % 180).reshape(H, W, -1)[..., :3]
            rgb[~np.isfinite(a)] = 0.55  # no frame at this position after the drift correction
            ax = fig.add_axes([j * MW / FW, 1 - (i + 1) * MH / FH, (MW - 0.03) / FW, (MH - 0.03) / FH])
            ax.imshow(rgb, interpolation="nearest")
            fp.clean(ax)
            if i == 0:
                ax.text(0.965, 0.965, "scan %d" % (k + 1), transform=ax.transAxes, fontsize=9, fontweight="bold", color="w", ha="right", va="top", bbox=fp.BOX)
            if j == 0:
                ax.text(0.035, 0.035, name, transform=ax.transAxes, fontsize=9, fontweight="bold", color=col, ha="left", va="bottom", bbox=fp.BOX)
            if i == 0 and j == 0:
                fp.direction_key(ax)
                ax.text(0.03, 0.97, "a", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="top", bbox=fp.WBOX)
            if i == 1 and j == 2:
                L = 500 / STEP_SCAN_NM
                ax.plot([W - 3.5 - L, W - 3.5], [H - 3, H - 3], color="w", lw=3, solid_capstyle="butt")
                ax.text(W - 3.5 - L / 2, H - 3.8, "500 nm", color="w", fontsize=8.5, fontweight="bold", ha="center", va="bottom")

    # ---- b: diffraction of the lower layer, standard frames averaged
    ds = dataset("scan01")
    C = Cart(float(ds.rmin), ds.nr, ds.nth, int(min(ds.rmin + ds.nr - 2, 94)))
    cen = C.r.shape[0] / 2
    vis = (~C.out) & (C.r <= RMAX)
    grids = [moved(scan01_index(s, dataset(s).W).reshape(H, W), k, fill=-1) for k, s in enumerate(DOSE_SCANS)]
    reg = np.zeros((H, W), bool)
    reg[18:, 3:-3] = True
    reg &= np.all([g >= 0 for g in grids], 0)
    print("lower-layer positions averaged:", int(reg.sum()))
    pats = []
    for k in SHOW:
        X = np.load(paths.out("real_full", "%s_Flattened.npz" % DOSE_SCANS[k]))["X"]
        pats.append(np.where(vis, C(X[grids[k][reg]].astype(np.float32).mean(0)), np.nan))
    v0 = pats[0][np.isfinite(pats[0])]
    lo, hi = np.percentile(v0, 1), np.percentile(v0, 99.7)
    cm = plt.get_cmap("magma").copy()
    cm.set_bad("k")
    for j, (k, v) in enumerate(zip(SHOW, pats)):
        ax = fig.add_axes([j * MW / FW, 0, (MW - 0.03) / FW, (MW - 0.03) / FH])
        ax.imshow(v, cmap=cm, vmin=lo, vmax=hi, interpolation="bilinear")
        ax.set_xlim(cen - RMAX - 2, cen + RMAX + 2)
        ax.set_ylim(cen + RMAX + 2, cen - RMAX - 2)
        fp.clean(ax)
        ax.text(0.965, 0.965, "scan %d" % (k + 1), transform=ax.transAxes, fontsize=9, fontweight="bold", color="w", ha="right", va="top")
        if j == 0:
            fp.letter(ax, "b")
            fp.bar(ax, cen - RMAX + 14, cen + RMAX - 6, 1.0 / CAL_SCAN, "1 nm$^{-1}$")

    # ---- c, d: plots in the right column
    x0, pw = (LW + 0.86) / FW, (FW - LW - 0.86 - 0.12) / FW
    ph = (FH / 2 - 0.5 - 0.42) / FH
    ax = fig.add_axes([x0, (FH / 2 + 0.5) / FH, pw, ph])
    A = np.array([on_scan1(k, "Flattened", "amp") for k in range(6)])
    ok = np.isfinite(A).all(0)
    v = np.nanmedian(A[:, ok], 1)
    v = 100 * v / v[0]
    print("arc strength relative to scan 1 (%):", np.round(v, 0))
    ax.plot(range(1, 7), v, color="0.25", marker="o", ms=6, lw=2.4, clip_on=False)
    ax.text(6, v[-1] - 10, "%.0f %%" % v[-1], fontsize=10, fontweight="bold", color="0.25", ha="right", va="top")
    ax.set_ylim(0, 105)
    ax.set_yticks([0, 50, 100])
    ax.set_ylabel("arc strength" + chr(10) + "[% of scan 1]")
    ax.text(-0.42, 1.06, "c", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="center")

    ax2 = fig.add_axes([x0, 0.5 / FH, pw, ph])
    for m, name, col, off in (("Flattened", "standard", DARK, 1.5), ("Blind patch", "blind patch", RED, -1.7)):
        ref = on_scan1(0, m)
        d = [float(np.nanmedian(fp.dd(on_scan1(k, m), ref))) for k in range(1, 6)]
        print(name, "direction change against scan 1, scans 2-6:", np.round(d, 1))
        ax2.plot(range(2, 7), d, color=col, marker="o", ms=6, lw=2.4, clip_on=False)
        ax2.text(*((3.6, d[2] + 1.5, name) if off > 0 else (6.15, d[3] - 3.0, name)), color=col, fontsize=9.5, fontweight="bold", va="center", ha="right")
    ax2.set_ylim(0, 12)
    ax2.set_yticks([0, 4, 8, 12])
    ax2.set_ylabel("direction change" + chr(10) + "from scan 1 [°]")
    ax2.text(-0.42, 1.06, "d", transform=ax2.transAxes, fontsize=13, fontweight="bold", ha="left", va="center")
    for a_ in (ax, ax2):
        a_.set_xticks(range(1, 7))
        a_.set_xlim(0.8, 6.2)
        a_.set_xlabel("scan number")
        for sp in ("top", "right"):
            a_.spines[sp].set_visible(False)
    save(fig, paths.out("figures", "fig4_damage"))
    save(fig, paths.out("figures", "figS_dose"))  # the name used in the SI


if __name__ == "__main__":
    main()
