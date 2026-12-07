"""Exploration: the Rose criterion for the arcs.  A reflection counts as visible in a single pattern when its
signal-to-noise ratio is at least 5.

Per pattern and ring (r +- 5 px), Friedel pairs averaged:
  signal  S = mean intensity in a +-20 deg window on the arcs  -  mean in the same window 90 deg away;
  noise   the same difference taken between windows at +45 and -45 deg from the arcs, where the two windows see the
          same thing, so the difference is noise only; sigma = robust standard deviation of it over all positions of
          that scan and method;
  SNR = S / sigma.
Where the arcs are is NOT taken from the pattern itself: it is the conventional (200) direction averaged over the 24
neighbouring positions of scan 1 (no network, the centre pattern left out), so no method can gain by fitting its own
noise.  The same windows are used for every method and scan (drift-corrected).
-> outputs/figures/explore_rose, outputs/rose.json        usage: python scripts/77_rose.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import DOSE_SCANS, dataset, load_paths
from denoise4dstem.plotting import apply, framed, panel, save

apply()
import matplotlib.pyplot as plt  # noqa: E402

H, W, HALF, WIN, ROSE = 50, 48, 5, 20.0, 5.0
SHIFTS = [(0, 0), (0, -1), (0, 0), (-1, 1), (0, 0), (0, 4)]
METH = (("Flattened", "standard", "0.25", "o"), ("N2N_binomial_big", "Noise2Noise, binomial split", "#5aa7e0", "s"), ("N2N_scan-to-scan_big", "Noise2Noise, two exposures", "#e0a030", "^"), ("Blind_patch", "blind patch", "#c0392b", "o"))


def folded(X, ds, r):
    k = int(round(r - ds.rmin))
    p = X[:, k - HALF : k + HALF + 1].mean(1)
    n = p.shape[-1]
    return 0.5 * (p[:, : n // 2] + p[:, n // 2 :]), 360.0 / n


def win_mean(p, step, centre):
    """mean of each profile in a +-WIN window around its own centre (deg, 180-periodic)."""
    th = np.arange(p.shape[-1]) * step
    d = np.abs((th[None] - centre[:, None] + 90) % 180 - 90)
    m = d <= WIN
    return (p * m).sum(1) / m.sum(1)


def main() -> None:
    paths = load_paths()
    # where the arcs are: neighbour-averaged conventional (200) direction of scan 1, centre left out
    ds = dataset("scan01")
    idx = scan01_index("scan01", ds.W)
    F = np.load(paths.out("real_full", "scan01_Flattened.npz"))["X"].astype(np.float32)
    k = int(round(ds.r200 - ds.rmin))
    c2 = np.fft.rfft(F[:, k - HALF : k + HALF + 1].mean(1), axis=-1)[:, 2][idx].reshape(H, W)
    pad = np.pad(c2, 2, mode="constant")
    tot = sum(pad[i : i + H, j : j + W] for i in range(5) for j in range(5)) - c2
    arc = ((-np.degrees(np.angle(tot)) / 2) % 180)  # (H, W) arc azimuth

    snr = {}
    for kk, s in enumerate(DOSE_SCANS):
        ds = dataset(s)
        idx = scan01_index(s, ds.W)
        sy, sx = SHIFTS[kk]
        # frame of scan k that sits on scan-1 position (y, x)
        yy, xx = np.mgrid[0:H, 0:W]
        y2, x2 = yy + sy, xx + sx
        ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
        fr = np.where(ok, idx[np.clip(y2, 0, H - 1) * W + np.clip(x2, 0, W - 1)], -1).ravel()
        good = fr >= 0
        for m, *_ in METH:
            X = np.load(paths.out("real_full", "%s_%s.npz" % (s, m)))["X"].astype(np.float32)
            for ring, r in (("200", ds.r200), ("110", ds.r110)):
                p, step = folded(X[fr[good]], ds, r)
                a = arc.ravel()[good]
                S = win_mean(p, step, a) - win_mean(p, step, a + 90)
                N = win_mean(p, step, a + 45) - win_mean(p, step, a - 45)
                sigma = 1.4826 * np.median(np.abs(N - np.median(N)))
                g = np.full(H * W, np.nan)
                g[good] = S / sigma
                snr[(s, m, ring)] = g.reshape(H, W)
    out = {}
    for m, lab, *_ in METH:
        for ring in ("200", "110"):
            med = [float(np.nanmedian(snr[(s, m, ring)])) for s in DOSE_SCANS]
            fr5 = [float(100 * np.nanmean(snr[(s, m, ring)][np.isfinite(snr[(s, m, ring)])] >= ROSE)) for s in DOSE_SCANS]
            out["%s|%s" % (lab, ring)] = dict(median_snr=med, percent_rose=fr5)
            print("%-13s (%s)  median SNR %s   SNR>=5: %s %%" % (lab, ring, np.round(med, 1), np.round(fr5)))
    json.dump(out, open(paths.out("rose.json"), "w"), indent=1)

    fig = plt.figure(figsize=(7.2, 6.3))
    gm = fig.add_gridspec(2, 6, left=0.06, right=0.915, top=0.95, bottom=0.55, wspace=0.05, hspace=0.18)
    cm = plt.get_cmap("magma").copy()
    cm.set_bad("0.85")
    im = None
    for i, (m, lab) in enumerate((("Flattened", "standard"), ("Blind_patch", "blind patch"))):
        for kk, s in enumerate(DOSE_SCANS):
            v = snr[(s, m, "200")]
            ax = fig.add_subplot(gm[i, kk])
            im = ax.imshow(v, cmap=cm, vmin=0, vmax=15, interpolation="nearest")
            framed(ax, lw=0.4)
            ax.set_xlabel("SNR ≥ 5: %.0f%%" % (100 * np.nanmean(v[np.isfinite(v)] >= ROSE)), fontsize=6.5, labelpad=2)
            if i == 0:
                ax.set_title("scan %d" % (kk + 1), fontsize=8)
            if kk == 0:
                ax.set_ylabel(lab, fontsize=7.5)
                if i == 0:
                    panel(ax, "a", x=-0.24, y=1.02)
    cax = fig.add_axes([0.925, 0.62, 0.011, 0.26])
    cb = fig.colorbar(im, cax=cax, ticks=[0, 5, 10, 15])
    cb.ax.tick_params(labelsize=6.5, length=1.5, pad=1)
    cb.ax.axhline(ROSE, color="w", lw=1.0)
    cb.set_label("signal-to-noise ratio of the (200) arcs", fontsize=6.5, labelpad=2)
    gc = fig.add_gridspec(2, 2, left=0.13, right=0.78, top=0.47, bottom=0.07, wspace=0.3, hspace=0.42)
    for i, (key, yl, top) in enumerate((("median_snr", "median SNR", None), ("percent_rose", "positions with" + chr(10) + "SNR ≥ 5 [%]", 100))):
        for j, ring in enumerate(("200", "110")):
            ax = fig.add_subplot(gc[i, j])
            for m, lab, col, mk in METH:
                ax.plot(range(1, 7), out["%s|%s" % (lab, ring)][key], color=col, marker=mk, ms=3.5, lw=1.2, label=lab)
            if i == 0:
                ax.axhline(ROSE, color="k", lw=0.6, ls=(0, (4, 3)))
                ax.text(6.25, ROSE, " Rose", fontsize=6, va="center", ha="left")
                ax.set_title("(%s) arcs" % ring, fontsize=8)
            ax.set_xticks(range(1, 7))
            ax.set_ylim(0, top)
            if i == 1:
                ax.set_xlabel("scan", fontsize=7.5)
            if j == 0:
                ax.set_ylabel(yl, fontsize=7.5)
                panel(ax, "bc"[i], x=-0.22, y=1.06)
            ax.tick_params(labelsize=7)
            ax.grid(lw=0.3, alpha=0.4)
            for sp in ("top", "right"):
                ax.spines[sp].set_visible(False)
            if i == 0 and j == 1:
                ax.legend(frameon=False, fontsize=7, loc="center left", bbox_to_anchor=(1.12, 0.5))
    save(fig, paths.out("figures", "explore_rose"))
    save(fig, paths.out("figures", "figS_rose"))  # the name used in the SI


if __name__ == "__main__":
    main()
