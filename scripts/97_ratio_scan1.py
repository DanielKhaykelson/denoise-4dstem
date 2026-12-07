"""The (110)/(200) arc intensity ratio within scan 1, blind patch (and conventional for comparison).
Arc intensity of a ring (r +- 5 px, Friedel pairs averaged) = +-20 deg window on the arcs minus the window 90 deg away;
arcs placed from the neighbour-averaged conventional (200) direction (centre left out).  Ratio R = S110 / S200.
Within-scan check with no beam damage between the two measurements: R from the output of binomial half A against R
from half B of the same frames.  Then the map of R, and the two wall layers compared.
-> outputs/figures/explore_ratio_scan1, outputs/ratio_scan1.npz        usage: python scripts/97_ratio_scan1.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import dataset, load_paths
from denoise4dstem.plotting import apply, framed, panel, save

apply()
import matplotlib.pyplot as plt  # noqa: E402

H, W, HALF, WIN = 50, 48, 5, 20.0
dd = lambda a, b: np.abs((a - b + 90) % 180 - 90)


def arcs(X, arc, k):
    p = X[:, k - HALF : k + HALF + 1].mean(1)
    n = p.shape[-1]
    p = 0.5 * (p[:, : n // 2] + p[:, n // 2 :])
    th = np.arange(n // 2) * (360.0 / n)
    w = lambda c: (p * (dd(th[None], c[:, None]) <= WIN)).sum(1) / (dd(th[None], c[:, None]) <= WIN).sum(1)
    return w(arc) - w(arc + 90)


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    idx = scan01_index("scan01", ds.W)
    k110, k200 = int(round(ds.r110 - ds.rmin)), int(round(ds.r200 - ds.rmin))
    Z = {m: np.load(paths.out("real_full", "scan01_%s.npz" % m)) for m in ("Flattened", "Blind_patch")}
    F = Z["Flattened"]["X"].astype(np.float32)[idx]
    p = F[:, k200 - HALF : k200 + HALF + 1].mean(1)
    c2 = np.fft.rfft(p, axis=-1)[:, 2].reshape(H, W)
    pad = np.pad(c2, 2, mode="constant")
    arc = ((-np.degrees(np.angle(sum(pad[i : i + H, j : j + W] for i in range(5) for j in range(5)) - c2)) / 2) % 180).ravel()
    upper, lower = dd(arc, 154) < 25, dd(arc, 54) < 25
    out = {}
    for m, lab in (("Flattened", "conventional"), ("Blind_patch", "blind patch")):
        R = {}
        for key in ("X", "XA", "XB"):
            X = Z[m][key].astype(np.float32)[idx]
            s1, s2 = arcs(X, arc, k110), arcs(X, arc, k200)
            R[key] = (s1, s2)
        thr = 0.5 * np.median(R["X"][1])
        good = (R["X"][1] > thr) & (R["XA"][1] > 0.5 * np.median(R["XA"][1])) & (R["XB"][1] > 0.5 * np.median(R["XB"][1]))
        ra, rb, r = R["XA"][0] / R["XA"][1], R["XB"][0] / R["XB"][1], R["X"][0] / R["X"][1]
        cc = np.corrcoef(ra[good], rb[good])[0, 1]
        print("%-13s n=%d  ratio half A vs half B: r %.2f | S110 r %.2f, S200 r %.2f | ratio median %.2f, IQR %.2f | upper layer %.2f, lower layer %.2f" % (
            lab, good.sum(), cc, np.corrcoef(R["XA"][0], R["XB"][0])[0, 1], np.corrcoef(R["XA"][1], R["XB"][1])[0, 1], np.median(r[good]),
            np.subtract(*np.percentile(r[good], [75, 25])), np.median(r[good & upper]), np.median(r[good & lower])))
        out[lab] = (np.where(good, r, np.nan).reshape(H, W), ra, rb, good, cc)
    np.savez(paths.out("ratio_scan1.npz"), conventional=out["conventional"][0], blind_patch=out["blind patch"][0], arc=arc.reshape(H, W))

    fig = plt.figure(figsize=(7.2, 3.3))
    gs = fig.add_gridspec(1, 2, left=0.03, right=0.53, top=0.88, bottom=0.1, wspace=0.06)
    cm = plt.get_cmap("viridis").copy()
    cm.set_bad("0.85")
    im = None
    for j, lab in enumerate(("conventional", "blind patch")):
        ax = fig.add_subplot(gs[0, j])
        im = ax.imshow(out[lab][0], cmap=cm, vmin=0.4, vmax=1.6, interpolation="nearest")
        framed(ax, lw=0.4)
        ax.set_title(lab, fontsize=8)
        if j == 0:
            panel(ax, "a", x=-0.1, y=1.06)
    cb = fig.colorbar(im, cax=fig.add_axes([0.545, 0.2, 0.012, 0.58]))
    cb.ax.tick_params(labelsize=6.5, length=1.5)
    cb.set_label("(110) / (200) arc intensity", fontsize=7)
    ax = fig.add_axes([0.71, 0.17, 0.28, 0.68])
    for lab, col in (("conventional", "0.6"), ("blind patch", "#c0392b")):
        _, ra, rb, good, cc = out[lab]
        ax.plot(ra[good], rb[good], ".", ms=1.5, color=col, alpha=0.5, label="%s, r = %.2f" % (lab, cc), rasterized=True)
    ax.plot([0, 2.5], [0, 2.5], color="k", lw=0.5)
    ax.set_xlim(0, 2.5)
    ax.set_ylim(0, 2.5)
    ax.set_aspect("equal")
    ax.set_xlabel("ratio from half A", fontsize=7.5)
    ax.set_ylabel("ratio from half B", fontsize=7.5)
    ax.tick_params(labelsize=7)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", markerscale=4)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    panel(ax, "b", x=-0.3, y=1.06)
    save(fig, paths.out("figures", "explore_ratio_scan1"))


if __name__ == "__main__":
    main()
