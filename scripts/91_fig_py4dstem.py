"""Figure for the py4DSTEM peak detection of scan 1 (90_py4dstem_peaks.py), conventional vs blind patch.
a  Bragg vector map: all detected peaks of the scan accumulated in the detector plane.
b  Six positions (random), the peaks py4DSTEM keeps; green = the two brightest.
Printed: share of peaks on a ring (r 40-52 or 58-70 px; 43% expected by chance), frames whose brightest peak is on a
ring, frames whose two brightest peaks are a Friedel pair (same ring radius +-5 px, 180 +- 20 deg).
-> outputs/figures/explore_py4dstem        usage: python scripts/91_fig_py4dstem.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from denoise4dstem.config import load_paths
from denoise4dstem.filters import masked_gaussian
from denoise4dstem.plotting import apply, framed, panel, save

apply()
import matplotlib.pyplot as plt  # noqa: E402

H, W, RMAX = 50, 48, 92
METH = (("Flattened", "standard", 2.0), ("Blind_patch", "blind patch", 1.0))


def main() -> None:
    paths = load_paths()
    root = Path(paths.out("py4dstem", "mask.npy")).parent
    valid, R = np.load(root / "mask.npy")
    valid = valid.astype(bool)
    cen = R.shape[0] / 2
    vis = valid & (R <= RMAX)
    cm = plt.get_cmap("magma").copy()
    cm.set_bad("white")
    rng = np.random.default_rng(1)
    pos = [(int(a), int(b)) for a, b in zip(rng.integers(2, H - 2, 6), rng.integers(2, W - 2, 6))]
    fig = plt.figure(figsize=(7.2, 5.0))
    ga = fig.add_gridspec(1, 2, left=0.25, right=0.75, top=0.955, bottom=0.6, wspace=0.08)
    gb = fig.add_gridspec(2, 6, left=0.07, right=0.995, top=0.52, bottom=0.01, wspace=0.04, hspace=0.05)
    for i, (m, lab, sg) in enumerate(METH):
        P = np.load(root / ("peaks_%s.npz" % m))
        r = np.hypot(P["qx"] - cen + 0.5, P["qy"] - cen + 0.5)
        keep = (r >= 40) & (r <= 88)
        ring = (np.abs(r - 46) <= 6) | (np.abs(r - 64) <= 6)
        fid = (P["rx"] * W + P["ry"]).astype(int)
        top_ring = pair = n = 0
        for f in np.unique(fid[keep]):
            s = np.flatnonzero(keep & (fid == f))
            s = s[np.argsort(-P["intensity"][s])]
            n += 1
            top_ring += bool(ring[s[0]])
            if len(s) > 1:
                a = np.degrees(np.arctan2(P["qx"][s[:2]] - cen, P["qy"][s[:2]] - cen))
                da = abs((a[0] - a[1] + 180) % 360 - 180)
                pair += bool(ring[s[0]] and abs(r[s[0]] - r[s[1]]) < 5 and abs(da - 180) < 20)
        print("%-13s peaks on a ring %.0f%% (chance 43%%) | brightest peak on a ring %.0f%% | two brightest are a Friedel pair %.0f%%" % (
            lab, 100 * ring[keep].mean(), 100 * top_ring / n, 100 * pair / n))
        acc = np.zeros(R.shape)
        np.add.at(acc, (np.clip(np.round(P["qx"][keep]).astype(int), 0, R.shape[0] - 1), np.clip(np.round(P["qy"][keep]).astype(int), 0, R.shape[1] - 1)), P["intensity"][keep])
        ax = fig.add_subplot(ga[0, i])
        ax.imshow(np.where(vis, masked_gaussian(valid, 1.5)(acc), np.nan), cmap=cm, interpolation="bilinear")
        ax.set_xlim(cen - RMAX - 1, cen + RMAX + 1)
        ax.set_ylim(cen + RMAX + 1, cen - RMAX - 1)
        framed(ax, lw=0.4)
        ax.set_title("%s\nFriedel pair in %.0f%% of patterns" % (lab, 100 * pair / n), fontsize=7.5)
        if i == 0:
            panel(ax, "a", x=-0.12, y=1.08)
        cube = np.load(root / ("scan01_%s.npy" % m), mmap_mode="r")
        g = masked_gaussian(valid, sg)
        for k, (y, x) in enumerate(pos):
            ax = fig.add_subplot(gb[i, k])
            v = np.where(vis, g(np.array(cube[y, x])), np.nan)
            fin = np.isfinite(v)
            ax.imshow(v, cmap=cm, vmin=np.percentile(v[fin], 1), vmax=np.percentile(v[fin], 99.7), interpolation="bilinear")
            s = np.flatnonzero(keep & (fid == y * W + x))
            s = s[np.argsort(-P["intensity"][s])]
            ax.scatter(P["qy"][s[2:]], P["qx"][s[2:]], s=34, facecolors="none", edgecolors="#7fd8ff", linewidths=0.8)
            ax.scatter(P["qy"][s[:2]], P["qx"][s[:2]], s=34, facecolors="none", edgecolors="#7CFC00", linewidths=1.3)
            ax.set_xlim(cen - RMAX - 1, cen + RMAX + 1)
            ax.set_ylim(cen + RMAX + 1, cen - RMAX - 1)
            framed(ax, lw=0.4)
            if k == 0:
                ax.set_ylabel(lab, fontsize=7.5)
                if i == 0:
                    panel(ax, "b", x=-0.3, y=1.02)
    save(fig, paths.out("figures", "explore_py4dstem"))
    save(fig, paths.out("figures", "figS_py4dstem"))  # the name used in the SI


if __name__ == "__main__":
    main()
