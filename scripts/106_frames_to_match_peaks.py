"""How many standard frames must be averaged to match ONE blind-patch frame, by standard PEAK FINDING (py4DSTEM).
Standard frames of scan 1 and scan 2 are averaged over N neighbouring scan positions (kernels of
104_frames_to_match.py), then analysed exactly like single frames in 92/93: py4DSTEM find_Bragg_disks, the two
brightest peaks, "pair" = Friedel pair on the (110) or (200) ring, "correct" = pair within 10 deg of the reference
direction (standard scan-1 pairs averaged over the 24 neighbours, as in 93).  Blind patch: single frames.
Three stages, because py4DSTEM lives in another environment:
  python scripts/106_frames_to_match_peaks.py export   (project env)   -> outputs/py4dstem/match/<name>.npy
  python scripts/106_frames_to_match_peaks.py detect   (py4DSTEM env)  -> outputs/py4dstem/match/peaks_<name>.npz
  python scripts/106_frames_to_match_peaks.py figure   (project env)   -> outputs/frames_to_match_peaks.json,
                                                                          outputs/figures/figS_frames_to_match_peaks
"""

import importlib
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "py4dstem" / "match"
H, W = 50, 48
NS = (1, 2, 3, 4, 5, 9, 25)


def export() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    m104 = importlib.import_module("104_frames_to_match")
    from denoise4dstem.config import dataset, load_paths
    from denoise4dstem.geometry import Cart

    paths = load_paths()
    OUT.mkdir(parents=True, exist_ok=True)
    ds = dataset("scan01")
    C = Cart(float(ds.rmin), ds.nr, ds.nth, int(min(ds.rmin + ds.nr - 2, 94)))
    for k, s in enumerate(("scan01", "scan02")):
        g = m104.grid(s, k)
        jobs = [("Flattened", "std", n) for n in NS] + [("Blind_patch", "patch", 1)]
        for meth, tag, n in jobs:
            X = np.load(paths.out("real_full", "%s_%s.npz" % (s, meth)))["X"]
            A, ok = m104.averaged(X, g, m104.KERNELS[n])
            cube = np.zeros((H, W) + C.r.shape, np.float16)
            for (y, x), fr in zip(np.argwhere(ok), A):
                im = np.nan_to_num(C(fr))
                im[C.out] = np.median(im[~C.out])
                cube[y, x] = im
            name = "%s_%s_N%d" % (s, tag, n)
            np.save(OUT / (name + ".npy"), cube)
            np.save(OUT / (name + "_ok.npy"), ok)
            print(name, int(ok.sum()), flush=True)


def detect() -> None:
    import py4DSTEM

    def kernel(shape, s1=3.0, s2=6.0):
        y, x = np.fft.fftfreq(shape[0]) * shape[0], np.fft.fftfreq(shape[1]) * shape[1]
        r2 = y[:, None] ** 2 + x[None] ** 2
        g = lambda s: np.exp(-r2 / (2 * s * s)) / (2 * np.pi * s * s)
        return g(s1) - g(s2)

    for f in sorted(OUT.glob("scan*_N*.npy")):
        if f.stem.endswith("_ok") or (OUT / ("peaks_%s.npz" % f.stem)).exists():
            continue
        cube = np.load(f).astype(np.float32)
        bv = py4DSTEM.DataCube(cube).find_Bragg_disks(template=kernel(cube.shape[2:]), corrPower=1, sigma_cc=2, subpixel="poly", minAbsoluteIntensity=0,
                                                      minRelativeIntensity=0.3, relativeToPeak=0, minPeakSpacing=12, edgeBoundary=4, maxNumPeaks=6)
        rows = [(rx, ry, qx, qy, it) for rx in range(H) for ry in range(W) for qx, qy, it in zip(bv.raw[rx, ry].qx, bv.raw[rx, ry].qy, bv.raw[rx, ry].I)]
        rows = np.array(rows, np.float32)
        np.savez(OUT / ("peaks_%s.npz" % f.stem), rx=rows[:, 0], ry=rows[:, 1], qx=rows[:, 2], qy=rows[:, 3], intensity=rows[:, 4])
        print(f.stem, len(rows), flush=True)


def figure() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    sys.path.insert(0, str(ROOT / "scripts"))
    import fig_paper as fp
    from denoise4dstem.config import load_paths
    from denoise4dstem.plotting import save

    import matplotlib.pyplot as plt

    p93 = importlib.import_module("93_fig_py4dstem_series")
    paths = load_paths()
    root = OUT.parent
    cen = np.load(root / "mask.npy").shape[-1] / 2
    z = np.nan_to_num(np.exp(2j * np.deg2rad(p93.pairs(np.load(root / "series" / "peaks_scan01_Flattened.npz"), cen))))
    pad = np.pad(z, 2, mode="constant")
    ref = np.degrees(np.angle(sum(pad[i : i + H, j : j + W] for i in range(5) for j in range(5)) - z)) / 2 % 180
    dd = lambda a, b: np.abs((a - b + 90) % 180 - 90)

    def one(tag, n):
        d1, d2 = (p93.pairs(np.load(OUT / ("peaks_%s_%s_N%d.npz" % (s, tag, n))), cen) for s in ("scan01", "scan02"))
        ok1, ok2 = (np.load(OUT / ("%s_%s_N%d_ok.npy" % (s, tag, n))) for s in ("scan01", "scan02"))
        e = dd(d1, d2)[ok1 & ok2]
        return dict(pair=float(100 * np.isfinite(d1)[ok1].mean()), correct=float(100 * (dd(d1, ref) <= 10)[ok1].mean()),
                    direction_deg=float(np.nanmedian(e)), both_scans=float(100 * np.isfinite(e).mean()), n=int(ok1.sum()))

    res = {"blind patch": one("patch", 1), "standard": {n: one("std", n) for n in NS}}
    print("blind patch, 1 frame:", {k: round(v, 1) for k, v in res["blind patch"].items()})
    for n in NS:
        print("standard, %2d frames:" % n, {k: round(v, 1) for k, v in res["standard"][n].items()})
    json.dump(res, open(paths.out("frames_to_match_peaks.json"), "w"), indent=1)

    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 9, "ytick.labelsize": 9})  # as in figS_pattern_correlation
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    for ax, key, lab in ((axs[0], "correct", "patterns with the" + chr(10) + "correct peak pair [%]"), (axs[1], "direction_deg", "direction difference," + chr(10) + "scan 1 vs scan 2 [°]")):
        ax.plot(NS, [res["standard"][n][key] for n in NS], color=fp.DARK, marker="o", ms=6, lw=2.4)
        ax.axhline(res["blind patch"][key], color=fp.RED, lw=2.4)
        ax.set_xscale("log")
        ax.set_xticks(NS)
        ax.set_xticklabels([str(n) for n in NS])
        ax.minorticks_off()
        ax.set_xlabel("standard patterns averaged")
        ax.set_ylabel(lab)
        ax.set_ylim(0, 100 if key == "correct" else None)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    axs[1].text(25, res["blind patch"]["direction_deg"] + 0.3, "blind patch," + chr(10) + "one pattern", color=fp.RED, fontsize=9, fontweight="bold", ha="right", va="bottom")
    axs[0].text(1.2, res["standard"][1]["correct"] - 4, "standard", color=fp.DARK, fontsize=9, fontweight="bold", ha="left", va="top")
    fig.tight_layout()
    save(fig, paths.out("figures", "figS_frames_to_match_peaks"))


if __name__ == "__main__":
    {"export": export, "detect": detect, "figure": figure}[sys.argv[1]]()
