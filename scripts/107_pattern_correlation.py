"""Standard against blind patch, pattern by pattern (Pearson correlation), with independent noise.
Scan 1 and scan 2 are separate exposures of the same area, so their noise is unrelated.
For every position: the pattern from scan 1 (one blind-patch frame, or the average of M standard frames) is
correlated, pixel by pixel, with the average of N standard frames of scan 2 at the same position.
Median over the positions that have all frames.
Reading: (1) a blind-patch frame of scan 1 against averaged standard frames of scan 2: does the single denoised frame
look like the average?  (2) how many standard frames of scan 1 must be averaged to agree with scan 2 as well as one
blind-patch frame does.
-> outputs/pattern_correlation.json, outputs/figures/explore_pattern_correlation   usage: python scripts/107_pattern_correlation.py
"""

import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import fig_paper as fp
from denoise4dstem.config import load_paths
from denoise4dstem.plotting import save

import matplotlib.pyplot as plt  # noqa: E402

H, W = fp.H, fp.W
NS = (1, 2, 3, 4, 5, 9, 25)


def main() -> None:
    m104 = importlib.import_module("104_frames_to_match")
    paths = load_paths()
    g1, g2 = m104.grid("scan01", 0), m104.grid("scan02", 1)
    load = lambda s, m: np.load(paths.out("real_full", "%s_%s.npz" % (s, m)))["X"]
    S1, S2, P1, P2 = load("scan01", "Flattened"), load("scan02", "Flattened"), load("scan01", "Blind_patch"), load("scan02", "Blind_patch")

    def stack(X, g, n):
        """-> (H*W, pixels) standardised patterns (zero mean, unit norm), NaN rows where frames are missing."""
        A, ok = m104.averaged(X, g, m104.KERNELS[n])
        A = A.reshape(len(A), -1).astype(np.float64)
        A -= A.mean(1, keepdims=True)
        A /= np.linalg.norm(A, axis=1, keepdims=True)
        out = np.full((H * W, A.shape[1]), np.nan, np.float32)
        out[ok.ravel()] = A
        return out

    T = {n: stack(S2, g2, n) for n in NS}  # targets: scan 2, standard, N averaged
    T["patch"] = stack(P2, g2, 1)
    rows = {"blind patch": stack(P1, g1, 1)}
    rows.update({"standard %d" % m: stack(S1, g1, m) for m in NS})
    use = np.all([np.isfinite(v[:, 0]) for v in list(T.values()) + list(rows.values())], 0)
    print("positions:", int(use.sum()))
    res = {}
    print("%-13s" % "scan 1 \ scan 2" + "".join("%9s" % ("std %s" % n if n != "patch" else "patch") for n in T))
    for name, A in rows.items():
        res[name] = {str(n): float(np.median((A[use] * B[use]).sum(1))) for n, B in T.items()}
        print("%-13s" % name + "".join("%9.3f" % v for v in res[name].values()))
    json.dump(res, open(paths.out("pattern_correlation.json"), "w"), indent=1)

    fig, axs = plt.subplots(1, 2, figsize=(7.2, 2.9))
    ax = axs[0]
    ax.plot(NS, [res["blind patch"][str(n)] for n in NS], color=fp.RED, marker="o", ms=6, lw=2.4)
    ax.plot(NS, [res["standard 1"][str(n)] for n in NS], color=fp.DARK, marker="o", ms=6, lw=2.4)
    ax.set_xlabel("standard patterns averaged (scan 2)")
    ax.set_ylabel("correlation with" + chr(10) + "one pattern of scan 1")
    ax.text(25, res["blind patch"]["25"] + 0.03, "blind patch", color=fp.RED, fontsize=9, fontweight="bold", ha="right", va="bottom")
    ax.text(25, res["standard 1"]["25"] + 0.03, "standard", color=fp.DARK, fontsize=9, fontweight="bold", ha="right", va="bottom")
    ax = axs[1]
    ax.plot(NS, [res["standard %d" % m]["25"] for m in NS], color=fp.DARK, marker="o", ms=6, lw=2.4)
    ax.axhline(res["blind patch"]["25"], color=fp.RED, lw=2.4)
    ax.text(1, res["blind patch"]["25"] + 0.03, "blind patch, one pattern", color=fp.RED, fontsize=9, fontweight="bold", ha="left", va="bottom")
    ax.set_xlabel("standard patterns averaged (scan 1)")
    ax.set_ylabel("correlation with the average" + chr(10) + "of 25 patterns of scan 2")
    for ax in axs:
        ax.set_xscale("log")
        ax.set_xticks(NS)
        ax.set_xticklabels([str(n) for n in NS])
        ax.minorticks_off()
        ax.set_ylim(0, 1)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
    fig.tight_layout()
    save(fig, paths.out("figures", "explore_pattern_correlation"))
    save(fig, paths.out("figures", "figS_pattern_correlation"))  # the name used in the SI


if __name__ == "__main__":
    main()
