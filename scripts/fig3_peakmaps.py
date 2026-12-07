"""Figure 3: what the blind patch does to the standard 2D analysis (peak finding) of the scan.
a  fibril-direction maps made by peak finding (py4DSTEM, 92_py4dstem_series.py): the direction of the two brightest
   peaks of a frame when they are a Friedel pair on the (110) or (200) ring (pairs() of 93_fig_py4dstem_series.py);
   dark grey = no such pair.  Standard frames (top) and blind-patch frames (bottom), scans 1, 3 and 6 on the scan-1
   raster.  The number in each map is the share of frames with a pair (right or wrong).
b  share of frames whose pair is correct (within 10 deg of the reference direction; outputs/py4dstem_series.json),
   scans 1-6.
-> outputs/figures/fig3_peakmaps          usage: python scripts/fig3_peakmaps.py
"""

import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from matplotlib.patches import Rectangle

import fig_paper as fp
from denoise4dstem.config import DOSE_SCANS, STEP_SCAN_NM, load_paths
from denoise4dstem.plotting import orient_rgb, save

import matplotlib.pyplot as plt  # noqa: E402

H, W, SHIFTS = fp.H, fp.W, fp.SHIFTS
RED, DARK, PINK = fp.RED, fp.DARK, fp.PINK
SHOW = (0, 2, 5)
NOPAIR = 0.22


def moved(a, k):
    sy, sx = SHIFTS[k]
    out = np.full((H, W), np.nan)
    ya, yb = slice(max(0, -sy), min(H, H - sy)), slice(max(0, sy), min(H, H + sy))
    xa, xb = slice(max(0, -sx), min(W, W - sx)), slice(max(0, sx), min(W, W + sx))
    out[ya, xa] = a[yb, xb]
    return out


def main() -> None:
    paths = load_paths()
    p93 = importlib.import_module("93_fig_py4dstem_series")
    root = Path(paths.out("py4dstem", "mask.npy")).parent
    cen = np.load(root / "mask.npy").shape[-1] / 2
    conv = lambda d: (90.0 - d) % 180  # py4DSTEM peak azimuth -> arc azimuth of the project

    FW = 7.2
    MW = 1.62
    MH = MW * H / W
    LW = 3 * MW
    FH = 2 * MH
    fig = plt.figure(figsize=(FW, FH))
    for i, (m, name, col) in enumerate((("Flattened", "standard", "w"), ("Blind_patch", "blind patch", PINK))):
        for j, k in enumerate(SHOW):
            s = DOSE_SCANS[k]
            valid = moved(np.load(root / "series" / ("%s_valid.npy" % s)).astype(float), k) > 0.5
            a = moved(conv(p93.pairs(np.load(root / "series" / ("peaks_%s_%s.npz" % (s, m))), cen)), k)
            rgb = orient_rgb((np.nan_to_num(a).ravel() + 90) % 180).reshape(H, W, -1)[..., :3]
            rgb[~np.isfinite(a)] = NOPAIR
            rgb[~valid] = 0.55
            frac = 100 * np.isfinite(a)[valid].mean()
            print("%-12s scan %d: frames with a pair %.0f %%" % (name, k + 1, frac))
            ax = fig.add_axes([j * MW / FW, 1 - (i + 1) * 0.5, (MW - 0.03) / FW, (MH - 0.03) / FH])
            ax.imshow(rgb, interpolation="nearest")
            fp.clean(ax)
            ax.text(0.965, 0.035, "%.0f %%" % frac, transform=ax.transAxes, fontsize=9, fontweight="bold", color="w", ha="right", va="bottom", bbox=fp.BOX)
            if i == 0:
                ax.text(0.965, 0.965, "scan %d" % (k + 1), transform=ax.transAxes, fontsize=9, fontweight="bold", color="w", ha="right", va="top", bbox=fp.BOX)
            if j == 0:
                ax.text(0.035, 0.035, name, transform=ax.transAxes, fontsize=9, fontweight="bold", color=col, ha="left", va="bottom", bbox=fp.BOX)
            if i == 0 and j == 0:
                ax.text(0.03, 0.97, "a", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="top", bbox=fp.WBOX)
            if i == 1 and j == 0:
                L = 500 / STEP_SCAN_NM
                ax.plot([2.5, 2.5 + L], [3.5, 3.5], color="w", lw=3, solid_capstyle="butt")
                ax.text(2.5 + L / 2, 4.6, "500 nm", color="w", fontsize=8.5, fontweight="bold", ha="center", va="top")

    # ---- b: correct pair against scan number
    res = json.load(open(paths.out("py4dstem_series.json")))
    x0, pw = (LW + 0.86) / FW, (FW - LW - 0.86 - 0.12) / FW
    ax = fig.add_axes([x0, 1.15 / FH, pw, (FH - 1.15 - 0.45) / FH])
    for key, name, col, dy in (("standard", "standard", DARK, -9), ("blind patch", "blind patch", RED, 7)):
        v = res[key]["correct"]
        print(name, "correct pair:", np.round(v, 0))
        ax.plot(range(1, 7), v, color=col, marker="o", ms=6, lw=2.4, clip_on=False)
        ax.text(6.15, 93 if dy > 0 else 8, name, color=col, fontsize=9.5, fontweight="bold", va="center", ha="right")
    ax.set_xticks(range(1, 7))
    ax.set_xlim(0.8, 6.2)
    ax.set_ylim(0, 100)
    ax.set_yticks([0, 25, 50, 75, 100])
    ax.set_xlabel("scan number")
    ax.set_ylabel("patterns with the" + chr(10) + "correct peak pair [%]")
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(-0.42, 1.06, "b", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="center")
    # legend for the grey of the maps
    lg = fig.add_axes([x0 - 0.5 / FW, 0.12 / FH, pw + 0.5 / FW, 0.3 / FH])
    lg.axis("off")
    lg.set_xlim(0, 1)
    lg.set_ylim(0, 1)
    lg.add_patch(Rectangle((0.0, 0.2), 0.09, 0.6, fc=str(NOPAIR), ec="none"))
    lg.text(0.13, 0.5, "no peak pair found", fontsize=9, va="center", ha="left")
    save(fig, paths.out("figures", "fig3_peakmaps"))


if __name__ == "__main__":
    main()
