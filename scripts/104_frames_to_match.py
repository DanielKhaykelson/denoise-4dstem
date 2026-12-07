"""How many standard frames must be averaged to match ONE blind-patch frame?
Standard frames of scan 1 (and scan 2) are averaged over N neighbouring scan positions, N = 1, 2, 3, 4, 5, 9, 25.
1  direction: (200) direction from the averaged frames, scan 1 against scan 2 (median difference over the positions).
   Both scans are averaged the same way, so the averaging of real structure favours the standard analysis.
2  detection: 2D peak finder with the Rose criterion (scripts/peaks2d.py; threshold 5 for standard frames, 10 for
   blind-patch frames, as calibrated before); fraction of positions with a (200) pair, and peaks per frame in the
   empty band between the rings and outside them (false peaks).
Blind patch: single frames, no averaging.
-> outputs/frames_to_match.json, outputs/figures/explore_frames_to_match     usage: python scripts/104_frames_to_match.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import fig45_110_fine as f4
import fig_paper as fp
from denoise4dstem.benchmark import NULL, scan01_index
from denoise4dstem.config import dataset, load_paths
from denoise4dstem.plotting import save
from peaks2d import Finder

import matplotlib.pyplot as plt  # noqa: E402

H, W, SHIFTS = fp.H, fp.W, fp.SHIFTS
RED, DARK = fp.RED, fp.DARK
KERNELS = {
    1: [(0, 0)],
    2: [(0, 0), (0, 1)],
    3: [(0, -1), (0, 0), (0, 1)],
    4: [(0, 0), (0, 1), (1, 0), (1, 1)],
    5: [(0, 0), (0, 1), (0, -1), (1, 0), (-1, 0)],
    9: [(a, b) for a in (-1, 0, 1) for b in (-1, 0, 1)],
    25: [(a, b) for a in range(-2, 3) for b in range(-2, 3)],
}


def grid(name, k):
    """frame index of scan `name` at every scan-1 position (drift corrected), -1 where there is none."""
    g = scan01_index(name, dataset(name).W).reshape(H, W)
    sy, sx = SHIFTS[k]
    out = np.full((H, W), -1)
    ya, yb = slice(max(0, -sy), min(H, H - sy)), slice(max(0, sy), min(H, H + sy))
    xa, xb = slice(max(0, -sx), min(W, W - sx)), slice(max(0, sx), min(W, W + sx))
    out[ya, xa] = g[yb, xb]
    return out


def averaged(X, g, offs):
    """mean of the frames at the offsets; -> frames (n, nr, nth), positions (n, 2) that have all of them."""
    yy, xx = np.mgrid[0:H, 0:W]
    ok = np.ones((H, W), bool)
    idx = []
    for dy, dx in offs:
        y2, x2 = yy + dy, xx + dx
        inb = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
        gi = np.where(inb, g[np.clip(y2, 0, H - 1), np.clip(x2, 0, W - 1)], -1)
        ok &= gi >= 0
        idx.append(gi)
    acc = 0
    for gi in idx:
        acc = acc + X[gi[ok]].astype(np.float32)
    return acc / len(offs), ok


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    g1, g2 = grid("scan01", 0), grid("scan02", 1)
    load = lambda s, m: np.load(paths.out("real_full", "%s_%s.npz" % (s, m)))["X"]
    S1, S2 = load("scan01", "Flattened"), load("scan02", "Flattened")
    P1, P2 = load("scan01", "Blind_patch"), load("scan02", "Blind_patch")
    F = Finder(ds.rmin, ds.nr, ds.nth)

    def measure(A, okA, B, okB, rose):
        both = okA & okB
        da = np.full((H, W), np.nan)
        db = np.full((H, W), np.nan)
        da[okA] = f4.direction(A, ds, ds.r200)
        db[okB] = f4.direction(B, ds, ds.r200)
        e = np.abs(f4.signed(da[both], db[both]))
        pk = F(A, rose)
        d200 = np.mean([bool(np.any(p["pair"] & (np.abs(p["r"] - ds.r200) < 5))) for p in pk])
        d110 = np.mean([bool(np.any(p["pair"] & (np.abs(p["r"] - ds.r110) < 5))) for p in pk])
        false = np.mean([int(np.sum((p["r"] >= NULL[0]) & (p["r"] <= NULL[1]))) for p in pk])
        return dict(direction_deg=float(np.median(e)), pair200=float(d200), pair110=float(d110), false_per_frame=float(false), n=int(len(A)))

    out = {}
    A, okA = averaged(P1, g1, KERNELS[1])
    B, okB = averaged(P2, g2, KERNELS[1])
    out["blind patch"] = measure(A, okA, B, okB, 10.0)
    print("blind patch, 1 frame:", out["blind patch"], flush=True)
    out["standard"] = {}
    for n, offs in KERNELS.items():
        A, okA = averaged(S1, g1, offs)
        B, okB = averaged(S2, g2, offs)
        out["standard"][n] = measure(A, okA, B, okB, 5.0)
        print("standard, %2d frames:" % n, out["standard"][n], flush=True)
    json.dump(out, open(paths.out("frames_to_match.json"), "w"), indent=1)

    ns = list(KERNELS)
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, key, lab, sc in ((axs[0], "direction_deg", "direction difference," + chr(10) + "scan 1 vs scan 2 (°)", 1), (axs[1], "pair200", "positions with" + chr(10) + "a (200) pair (%)", 100)):
        v = [sc * out["standard"][n][key] for n in ns]
        b = sc * out["blind patch"][key]
        ax.plot(ns, v, color=DARK, marker="o", ms=6, lw=2.4)
        ax.axhline(b, color=RED, lw=2.4)
        ax.set_xscale("log")
        ax.set_xticks(ns)
        ax.set_xticklabels([str(n) for n in ns])
        ax.minorticks_off()
        ax.set_xlabel("standard frames averaged")
        ax.set_ylabel(lab)
        ax.set_ylim(0, None)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[0].text(25, out["blind patch"]["direction_deg"] + 0.25, "blind patch, one frame", color=RED, fontsize=9, fontweight="bold", ha="right", va="bottom")
    axs[0].text(1.15, out["standard"][1]["direction_deg"], "standard", color=DARK, fontsize=9, fontweight="bold", ha="left", va="bottom")
    fig.tight_layout()
    save(fig, paths.out("figures", "explore_frames_to_match"))
    save(fig, paths.out("figures", "figS_frames_to_match"))  # the version kept for the SI


if __name__ == "__main__":
    main()
