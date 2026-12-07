"""SI figure: the fibril direction map repeats in a second scan.
a, b  direction from blind-patch frames, scan 1 and scan 2 (two separate exposures of the same area).
c     difference of direction between scan 1 and scan 2 at each position, cumulative over all positions, standard
      and blind patch; dashed lines at the medians (the numbers quoted in the main text).
Directions: outputs/real_maps.npz, as in the main direction figure (scripts/fig_paper.py).
-> outputs/figures/figS_direction_repeat          usage: python scripts/figS_direction_repeat.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import fig_paper as fp
from denoise4dstem.config import STEP_SCAN_NM, load_paths
from denoise4dstem.plotting import orient_rgb, save

import matplotlib.pyplot as plt  # noqa: E402

H, W = fp.H, fp.W
RED, DARK = fp.RED, fp.DARK


def main() -> None:
    paths = load_paths()
    Z = np.load(paths.out("real_maps.npz"))
    az = lambda s, m: Z["%s|%s|az" % (s, m)].astype(float)
    FW = 7.2
    MW = 2.35
    MH = MW * H / W
    fig = plt.figure(figsize=(FW, MH))
    for j, s in enumerate(("scan01", "scan02")):
        a = az(s, "Blind patch")
        rgb = orient_rgb((np.nan_to_num(a).ravel() + 90) % 180).reshape(H, W, -1)[..., :3]
        rgb[~np.isfinite(a)] = 1.0
        ax = fig.add_axes([j * MW / FW, 0, (MW - 0.03) / FW, 1])
        ax.imshow(rgb, interpolation="nearest")
        fp.clean(ax)
        ax.text(0.03, 0.97, "ab"[j], transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="top", bbox=fp.WBOX)
        ax.text(0.15, 0.965, "scan %d" % (j + 1), transform=ax.transAxes, fontsize=9, fontweight="bold", ha="left", va="top", bbox=fp.WBOX)
        if j == 0:
            fp.direction_key(ax)
            L = 500 / STEP_SCAN_NM
            ax.plot([2.5, 2.5 + L], [H - 3, H - 3], color="w", lw=3, solid_capstyle="butt")
            ax.text(2.5 + L / 2, H - 3.8, "500 nm", color="w", fontsize=8.5, fontweight="bold", ha="center", va="bottom")
    ax = fig.add_axes([(2 * MW + 0.62) / FW, 0.5 / MH, (FW - 2 * MW - 0.72) / FW, (MH - 0.5 - 0.25) / MH])
    for m, name, col, yt in (("Flattened", "standard", DARK, 14), ("Blind patch", "blind patch", RED, 30)):
        e = fp.dd(az("scan01", m), az("scan02", m))
        v = np.sort(e[np.isfinite(e)])
        med = float(np.median(v))
        print("%-12s median %.2f deg, n=%d" % (name, med, len(v)))
        ax.plot(v, 100 * np.arange(1, len(v) + 1) / len(v), color=col, lw=2.4)
        ax.plot([med, med], [0, 50], color=col, lw=1.0, ls=(0, (4, 3)))
        ax.text(19.5, yt, "%s  %.1f°" % (name, med), color=col, fontsize=9, fontweight="bold", ha="right", va="center")
    ax.plot([0, 6.0], [50, 50], color="0.5", lw=0.8, ls=(0, (4, 3)))
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 100)
    ax.set_xticks([0, 5, 10, 15, 20])
    ax.set_yticks([0, 50, 100])
    ax.set_xlabel("direction difference," + chr(10) + "scan 1 vs scan 2 [°]")
    ax.set_ylabel("positions within" + chr(10) + "that difference [%]", labelpad=1)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.text(0.05, 1.0, "c", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="center")
    ax.xaxis.label.set_size(10); ax.yaxis.label.set_size(10); ax.tick_params(labelsize=9)
    save(fig, paths.out("figures", "figS_direction_repeat"))


if __name__ == "__main__":
    main()
