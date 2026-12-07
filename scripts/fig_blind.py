"""Figure: the structured blind-spot network ("blind patch").
a  Principle on a real polar frame: grid of hidden patches (7 radial x 3 azimuthal bins), one enlarged with its target.
b  Reach of the correlation between the two binomial halves of scan 1 in the polar frame (tools_check/half_cov_reach.json,
   computed here on first run): the patch covers it.
c  Patch-size series and d sharing-strength sweep (outputs/sim/reviewer.json, charge-sharing simulation, dose 1).
-> outputs/figures/fig_blind            usage: python scripts/fig_blind.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from denoise4dstem.config import dataset, load_paths
from denoise4dstem.data import load_halves
from denoise4dstem.noise import flatten
from denoise4dstem.plotting import apply, panel, save

apply()
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

HR, HT, STRIDE, LAG = 3, 1, 8, 5
RED, BLUE, DARK = "#c0392b", "#8ec1ea", "0.25"


def reach(paths):
    """Correlation of half A at p with half B at p + (dr, dtheta), minus the same with B of the NEXT frame (same specimen,
    no shared electron), in the ring without reflections (74-86 px), normalised by the variance of a half."""
    fn = paths.out("tools_check", "half_cov_reach.json")
    if fn.exists():
        return json.load(open(fn))
    ds = dataset("scan01")
    A, B = load_halves(paths, ds)
    rows = slice(int(74 - ds.rmin), int(86 - ds.rmin))
    a = A - A.mean(0)
    b = B - B.mean(0)
    var = float((a[:, rows] ** 2).mean())
    C = np.zeros((2 * LAG + 1, 2 * LAG + 1))
    for i, dr in enumerate(range(-LAG, LAG + 1)):
        for j, dt in enumerate(range(-LAG, LAG + 1)):
            s = np.roll(np.roll(b, -dr, 1), -dt, 2)[:, rows]
            C[i, j] = float((a[:-1, rows] * s[:-1]).mean() - (a[:-1, rows] * s[1:]).mean()) / var
    out = dict(corr=C.tolist(), lag=LAG, frame=flatten((A + B)[1789:1790])[0].tolist())
    json.dump(out, open(fn, "w"))
    return out


def main() -> None:
    paths = load_paths()
    R = reach(paths)
    rv = json.load(open(paths.out("sim", "reviewer.json")))
    fig = plt.figure(figsize=(7.1, 5.6))
    gs = fig.add_gridspec(2, 12, hspace=0.45, wspace=1.6, height_ratios=[1, 1.05])
    gb = gs[1, :].subgridspec(1, 4, wspace=0.62)
    # a: principle
    ax = fig.add_subplot(gs[0, :7])
    F = np.array(R["frame"])
    nr, nth = F.shape
    ax.imshow(
        F,
        cmap="magma",
        aspect="auto",
        vmin=np.percentile(F, 2),
        vmax=np.percentile(F, 99.7),
        origin="lower",
        interpolation="nearest",
    )
    for y in range(4, nr, STRIDE):
        for x in range(4, nth, STRIDE):
            ax.add_patch(
                Rectangle((x - HT - 0.5, y - HR - 0.5), 2 * HT + 1, 2 * HR + 1, fc="w", ec="none", alpha=0.85)
            )
    ax.set_xlabel("azimuth [2° bins]")
    ax.set_ylabel("radius [1 px bins]")
    ax.set_xlim(-0.5, 89.5)
    ax.set_title(
        "one training input (polar pattern, patches hidden)", fontsize=7, loc="left"
    )
    ins = ax.inset_axes([0.70, 0.48, 0.28, 0.5])
    x0, y0 = 44, 28
    ins.imshow(
        F[y0 - 7 : y0 + 8, x0 - 7 : x0 + 8],
        cmap="magma",
        vmin=np.percentile(F, 2),
        vmax=np.percentile(F, 99.7),
        origin="lower",
        aspect="auto",
        interpolation="nearest",
    )
    ins.add_patch(Rectangle((7 - HT - 0.5, 7 - HR - 0.5), 2 * HT + 1, 2 * HR + 1, fc="w", ec="k", lw=0.6))
    ins.add_patch(Rectangle((6.5, 6.5), 1, 1, fc=RED, ec="none"))
    ins.set_xticks([])
    ins.set_yticks([])
    ins.text(
        0.5,
        0.04,
        "hidden patch,\ntarget (red)",
        transform=ins.transAxes,
        fontsize=6,
        color="w",
        ha="center",
        va="bottom",
        bbox=dict(fc="k", ec="none", alpha=0.65, pad=1.2),
    )
    for s in ins.spines.values():
        s.set_visible(True)
        s.set_color("w")
        s.set_linewidth(0.8)
    panel(ax, "a", x=-0.07)
    # b: reach of the correlation
    ax = fig.add_subplot(gs[0, 8:])
    C = np.array(R["corr"])
    L = R["lag"]
    im = ax.imshow(
        C,
        cmap="magma",
        vmin=0,
        vmax=max(C.max(), 1e-3),
        origin="lower",
        extent=(-L - 0.5, L + 0.5, -L - 0.5, L + 0.5),
        aspect="auto",
    )
    ax.add_patch(
        Rectangle((-HT - 0.5, -HR - 0.5), 2 * HT + 1, 2 * HR + 1, fc="none", ec="w", lw=1.2, ls="--")
    )
    ax.set_xlabel("azimuthal offset [bins]")
    ax.set_ylabel("radial offset [bins]")
    ax.set_xticks(range(-4, 5, 2))
    ax.set_yticks(range(-4, 5, 2))
    ax.set_title("correlation between the halves", fontsize=7, loc="left")
    cb = fig.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    cb.ax.tick_params(labelsize=6.5)
    cb.set_label("correlation (r)", fontsize=7)
    for s in ("top", "right"):
        ax.spines[s].set_visible(True)
    panel(ax, "b", x=-0.2)
    # c: patch size
    P = rv["patch"]["cs d1"]
    names = ["1x1", "3x1", "3x3", "5x3", "7x3", "7x5", "7x7"]
    x = np.arange(len(names))
    get = lambda k, f: [
        f([P["Blind patch %s" % n][str(s)][k] for s in range(6)]) if f else P["Blind patch %s" % n]["0"][k]
        for n in names
    ]
    for k, (key, yl, f, lim) in enumerate(
        (
            ("orient", "orientation error [°]", None, (0, 7.5)),
            ("fidelity", "fidelity (r)", None, (0, 1)),
            ("f1_200", "(200) peak F1", max, (0.6, 0.8)),
        )
    ):
        ax = fig.add_subplot(gb[0, k])
        v = get(key, f)
        ax.plot(x, v, color=RED, marker="o", ms=3.2, lw=1.1)
        ax.plot([4], [v[4]], "o", ms=7, mfc="none", mec="k", mew=0.7)
        ax.set_xticks(x)
        ax.set_xticklabels([n.replace("x", "×") for n in names], rotation=60, fontsize=6.5)
        ax.set_ylim(*lim)
        ax.set_ylabel(yl)
        ax.grid(axis="y", lw=0.3, color="0.9")
        ax.set_axisbelow(True)
        if k == 0:
            ax.set_title("patch size (radial × azimuthal)", fontsize=7, loc="left")
            panel(ax, "c", x=-0.3)
        if k == 1:
            ax.set_xlabel("1×1: plain blind spot;  circle: measured reach", fontsize=6.5)
    # d: sharing strength
    ax = fig.add_subplot(gb[0, 3])
    S = rv["strength"]
    labs = sorted(k for k in S)
    hc = [S[k]["half_corr"] for k in labs]
    for m, lab, col, mk in (
        ("Flattened", "standard", DARK, "o"),
        ("N2N binomial", "Noise2Noise, binomial split", BLUE, "s"),
        ("Blind patch 7x3", "blind patch", RED, "o"),
    ):
        ax.plot(hc, [S[k][m]["0"]["orient"] for k in labs], color=col, marker=mk, ms=3.2, lw=1.1, label=lab)
    ax.set_xlabel("correlation of the halves")
    ax.set_ylabel("orientation error [°]")
    ax.set_ylim(0, 10)
    ax.legend(frameon=False, fontsize=6.5, loc="upper left", handlelength=1.5, borderaxespad=0.2)
    ax.grid(lw=0.3, color="0.9")
    ax.set_axisbelow(True)
    ax.set_title("charge-sharing strength", fontsize=7, loc="left")
    panel(ax, "d", x=-0.3)
    save(fig, paths.out("figures", "fig_blind"))


if __name__ == "__main__":
    main()
