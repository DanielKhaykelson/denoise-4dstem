"""Standard analysis (py4DSTEM peak detection, 92_py4dstem_series.py) through the dose series, with and without
denoising.  Per frame: the two brightest peaks; "pair" = they are a Friedel pair on a ring (same radius +-5 px on the
(110) or (200) ring, 180 +- 20 deg apart); "correct" = pair whose direction is within 10 deg of the reference.
Reference direction: conventional scan 1 pairs, averaged over the 24 neighbouring positions (centre left out),
drift-corrected for each scan.
a  frames with a pair, and frames with a correct pair, against the scan number;
b  maps of the frames with a correct pair, conventional and blind patch.
-> outputs/figures/explore_py4dstem_series, outputs/py4dstem_series.json     usage: python scripts/93_fig_py4dstem_series.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from matplotlib.colors import ListedColormap

from denoise4dstem.config import DOSE_SCANS, load_paths
from denoise4dstem.plotting import apply, framed, panel, save

apply()
import matplotlib.pyplot as plt  # noqa: E402

H, W = 50, 48
SHIFTS = [(0, 0), (0, -1), (0, 0), (-1, 1), (0, 0), (0, 4)]
METH = (("Flattened", "standard", "0.25", "o"), ("N2N_binomial_big", "Noise2Noise, binomial split", "#5aa7e0", "s"), ("N2N_scan-to-scan_big", "Noise2Noise, two exposures", "#e0a030", "^"), ("Blind_patch", "blind patch", "#c0392b", "o"))


def pairs(P, cen):
    """-> (H, W) direction of the brightest pair in deg (NaN where the two brightest peaks are not a pair)."""
    r = np.hypot(P["qx"] - cen + 0.5, P["qy"] - cen + 0.5)
    az = np.degrees(np.arctan2(P["qx"] - cen + 0.5, P["qy"] - cen + 0.5))
    keep = (r >= 40) & (r <= 88)
    ring = (np.abs(r - 46) <= 6) | (np.abs(r - 64) <= 6)
    fid = (P["rx"] * W + P["ry"]).astype(int)
    out = np.full(H * W, np.nan)
    order = np.lexsort((-P["intensity"], fid))
    order = order[keep[order]]
    start = np.flatnonzero(np.r_[True, np.diff(fid[order]) != 0])
    for a, b in zip(start, np.r_[start[1:], len(order)]):
        if b - a < 2:
            continue
        i, j = order[a], order[a + 1]
        da = abs((az[i] - az[j] + 180) % 360 - 180)
        if ring[i] and abs(r[i] - r[j]) < 5 and abs(da - 180) < 20:
            out[fid[i]] = az[i] % 180
    return out.reshape(H, W)


def to_scan1(a, k):
    """a map on the raster of scan k, drawn on the raster of scan 1 (as in every other figure)."""
    sy, sx = SHIFTS[k]
    out = np.full((H, W), np.nan)
    ya, yb = slice(max(0, -sy), min(H, H - sy)), slice(max(0, sy), min(H, H + sy))
    xa, xb = slice(max(0, -sx), min(W, W - sx)), slice(max(0, sx), min(W, W + sx))
    out[ya, xa] = a[yb, xb]
    return out


def main() -> None:
    paths = load_paths()
    root = Path(paths.out("py4dstem", "mask.npy")).parent
    cen = np.load(root / "mask.npy").shape[-1] / 2
    D = {(s, m): pairs(np.load(root / "series" / ("peaks_%s_%s.npz" % (s, m))), cen) for s in DOSE_SCANS for m, *_ in METH}
    valid = {s: np.load(root / "series" / ("%s_valid.npy" % s)) for s in DOSE_SCANS}
    z = np.nan_to_num(np.exp(2j * np.deg2rad(D[("scan01", "Flattened")])))
    pad = np.pad(z, 2, mode="constant")
    ref = np.degrees(np.angle(sum(pad[i : i + H, j : j + W] for i in range(5) for j in range(5)) - z)) / 2 % 180
    res, cmap_ = {}, {}
    for m, lab, *_ in METH:
        res[lab] = dict(pair=[], correct=[])
        for k, s in enumerate(DOSE_SCANS):
            sy, sx = SHIFTS[k]
            r = np.full((H, W), np.nan)
            ya, yb = slice(max(0, sy), min(H, H + sy)), slice(max(0, -sy), min(H, H - sy))
            xa, xb = slice(max(0, sx), min(W, W + sx)), slice(max(0, -sx), min(W, W - sx))
            r[ya, xa] = ref[yb, xb]
            d = np.abs((D[(s, m)] - r + 90) % 180 - 90)
            ok = valid[s] & np.isfinite(r)
            corr = np.where(ok, (d <= 10).astype(float), np.nan)
            cmap_[(s, m)] = corr
            res[lab]["pair"].append(float(100 * np.isfinite(D[(s, m)])[valid[s]].mean()))
            res[lab]["correct"].append(float(100 * np.nanmean(corr)))
        print("%-13s pair %s | correct pair %s" % (lab, np.round(res[lab]["pair"]), np.round(res[lab]["correct"])))
    json.dump(res, open(paths.out("py4dstem_series.json"), "w"), indent=1)

    fig = plt.figure(figsize=(7.2, 5.4))
    ga = fig.add_gridspec(1, 2, left=0.13, right=0.8, top=0.95, bottom=0.62, wspace=0.3)
    for j, (key, title) in enumerate((("pair", "two brightest peaks are a Friedel pair"), ("correct", "... and point in the right direction"))):
        ax = fig.add_subplot(ga[0, j])
        for m, lab, col, mk in METH:
            ax.plot(range(1, 7), res[lab][key], color=col, marker=mk, ms=3.5, lw=1.2, label=lab)
        ax.set_xticks(range(1, 7))
        ax.set_ylim(0, 100)
        ax.set_xlabel("scan", fontsize=7.5)
        ax.set_title(title, fontsize=7.5)
        ax.tick_params(labelsize=7)
        ax.grid(lw=0.3, alpha=0.4)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        if j == 0:
            ax.set_ylabel("patterns [%]", fontsize=7.5)
            panel(ax, "a", x=-0.26, y=1.06)
        else:
            ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.02, 0.5))
    gb = fig.add_gridspec(2, 6, left=0.06, right=0.995, top=0.5, bottom=0.04, wspace=0.05, hspace=0.16)
    cat = ListedColormap(["0.88", "#7b2382"])
    cat.set_bad("white")
    for i, (m, lab) in enumerate((("Flattened", "standard"), ("Blind_patch", "blind patch"))):
        for k, s in enumerate(DOSE_SCANS):
            ax = fig.add_subplot(gb[i, k])
            ax.imshow(to_scan1(cmap_[(s, m)], k), cmap=cat, vmin=0, vmax=1, interpolation="nearest")
            framed(ax, lw=0.4)
            ax.set_xlabel("%.0f%%" % (100 * np.nanmean(cmap_[(s, m)])), fontsize=6.5, labelpad=2)
            if i == 0:
                ax.set_title("scan %d" % (k + 1), fontsize=8)
            if k == 0:
                ax.set_ylabel(lab, fontsize=7.5)
                if i == 0:
                    panel(ax, "b", x=-0.26, y=1.04)
    save(fig, paths.out("figures", "explore_py4dstem_series"))
    save(fig, paths.out("figures", "figS_py4dstem_series"))  # the name used in the SI


if __name__ == "__main__":
    main()
