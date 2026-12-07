"""SI figure: the same simulated scan on a detector with independent counts and on the charge-sharing detector.

Simulation at the count level of scan 1 (scripts 31/41/58 of the earlier benchmark; results in outputs/sim/).  For
each method, the post-filter with the highest (200) peak F1.  Count splitting matches training between two scans
when the counts are independent and loses most of its gain with charge sharing; the blind patch does not.
-> outputs/figures/figS_sim_detectors, outputs/sim_detectors.json      usage: python scripts/figS_sim_detectors.py
"""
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

METH = (("Flattened", "standard"), ("N2N binomial, big", "Noise2Noise" + chr(10) + "binomial" + chr(10) + "split"), ("N2N scan-to-scan, big", "Noise2Noise" + chr(10) + "two" + chr(10) + "exposures"), ("Blind patch", "blind" + chr(10) + "patch"))
C_IID, C_CS = "0.72", fp.RED


def main() -> None:
    paths = load_paths()
    res = {"iid": json.load(open(paths.out("sim", "sim_benchmark.json")))["1"], "cs": json.load(open(paths.out("sim", "charge_sharing_benchmark.json")))["1"]}
    bp = json.load(open(paths.out("sim", "blind_patch_sim.json")))
    out = {}
    for m, lab in METH:
        name = lab.replace(chr(10), " ")
        out[name] = {}
        for det in ("iid", "cs"):
            if m == "Blind patch":
                v = max(bp[det]["1"].values(), key=lambda r: r["f1_200"])
                out[name][det] = dict(orientation_deg=v["orient"], fidelity=v["fidelity"])
            else:
                c = {k: v for k, v in res[det].items() if k.split("|")[0] == m}
                v = c[max(c, key=lambda q: c[q]["200"]["peak_f1"])]
                out[name][det] = dict(orientation_deg=v["orient"]["median"], fidelity=v["fidelity"]["pos"])
        print("%-18s independent %.1f deg, r %.2f | charge sharing %.1f deg, r %.2f" % (name, *[out[name][d][k] for d in ("iid", "cs") for k in ("orientation_deg", "fidelity")]))
    json.dump(out, open(paths.out("sim_detectors.json"), "w"), indent=1)

    plt.rcParams.update({"font.size": 10, "axes.labelsize": 10, "xtick.labelsize": 6.8, "ytick.labelsize": 9})
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.2))
    x, w = np.arange(len(METH)), 0.38
    for ax, key, yl, fmt, let in ((axs[0], "orientation_deg", "direction error [°]", "%.1f", "a"), (axs[1], "fidelity", "correlation with the" + chr(10) + "noiseless pattern", "%.2f", "b")):
        for det, col, dx, lab in (("iid", C_IID, -w / 2, "independent counts"), ("cs", C_CS, w / 2, "charge sharing")):
            v = [out[l.replace(chr(10), " ")][det][key] for _, l in METH]
            ax.bar(x + dx, v, w * 0.94, color=col, lw=0, label=lab)
            for xx, vv in zip(x + dx, v):
                ax.text(xx, vv, fmt % vv, ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x)
        ax.set_xticklabels([l for _, l in METH])
        ax.set_ylabel(yl)
        ax.tick_params(axis="x", length=0)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.text(-0.2, 1.04, let, transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="bottom")
    axs[1].set_ylim(0, 1.12)
    axs[0].set_ylim(0, 8.2)
    axs[0].legend(frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1.02, 1.12))
    fig.tight_layout()
    save(fig, paths.out("figures", "figS_sim_detectors"))


if __name__ == "__main__":
    main()
