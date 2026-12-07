"""Figure: detector charge sharing, measured and put into the simulation.
a  Correlation of the two binomial halves of one frame against binning (tools/charge_sharing.py): real scan 1, the
   simulation with independent counts, and the simulation with the fitted charge-sharing detector.
b-d  Simulation at the dose of scan 1, independent counts vs charge-sharing detector, each method at its best
   post-filter: (200) peak F1 at 1 % false alarms, (200) orientation error, 2D fidelity.
-> outputs/figures/fig_charge_sharing        (first run computes outputs/tools_check/cs_model_stats.json)
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np

from denoise4dstem.config import load_paths
from denoise4dstem.plotting import apply, panel, save

apply()
import matplotlib.pyplot as plt  # noqa: E402

METH = [
    ("Flattened", "conven-\ntional"),
    ("Noise2Void", "Noise2\nVoid"),
    ("N2N binomial", "N2N,\ncount\nsplit"),
    ("N2N binomial, big", "N2N,\nbig"),
    ("N2N scan-to-scan", "N2N,\ntwo\nscans"),
    ("N2N neighbours", "N2N +\n3×3\nneigh."),
]
C_IID, C_CS = "#b9d6ee", "#0b3c6d"


def best(res, d, m):
    c = {k: v for k, v in res.get(d, {}).items() if k.split("|")[0] == m}
    return c[max(c, key=lambda q: c[q]["200"]["peak_f1"])] if c else None


def model_stats(paths):
    fn = paths.out("tools_check", "cs_model_stats.json")
    if not fn.exists():
        import importlib
        from charge_sharing import measure

        f = importlib.import_module("43_cs_fit")
        out = {}
        for k, (qs, qd) in (("iid", (0.0, 0.0)), ("cs", (0.5, 0.3))):
            out[k] = measure(f.frames(qs, qd, n=400), 380, log=lambda s: None)
        json.dump(out, open(fn, "w"), indent=1)
    return json.load(open(fn))


def main() -> None:
    paths = load_paths()
    d = "1"
    iid = json.load(open(paths.out("sim", "sim_benchmark.json")))
    cs = json.load(open(paths.out("sim", "charge_sharing_benchmark.json")))
    real = json.load(open(paths.out("tools_check", "charge_sharing_scan01_clean_frames.json")))
    ms = model_stats(paths)
    pk = json.load(open(paths.out("sim", "peaks_sim.json")))
    fig, axs = plt.subplots(
        2, 2, figsize=(7.1, 5.3), gridspec_kw=dict(hspace=0.6, wspace=0.26, width_ratios=[1, 1])
    )
    ax = axs[0, 0]
    b = ["1", "2", "4", "8"]
    x = np.arange(4)
    ax.plot(
        x,
        [real["half_corr"][k] for k in b],
        "o-",
        color="#c0392b",
        ms=4,
        lw=1.2,
        label="real scan 1 (Medipix3)",
    )
    ax.plot(
        x,
        [ms["cs"]["half_corr"][k] for k in b],
        "s--",
        color=C_CS,
        ms=3.5,
        lw=1,
        label="simulation, charge sharing",
    )
    ax.plot(
        x,
        [ms["iid"]["half_corr"][k] for k in b],
        "o:",
        color="0.5",
        ms=3.5,
        lw=1,
        label="simulation, independent counts",
    )
    ax.set_xticks(x)
    ax.set_xticklabels([r"%s$\times$%s" % (k, k) for k in b])
    ax.set_xlabel("binning (pixels)")
    ax.set_ylabel("correlation of the two\nbinomial halves")
    ax.set_ylim(-0.04, 0.68)
    ax.axhline(0, color="k", lw=0.4)
    ax.legend(frameon=False, fontsize=6.5, loc="center right", bbox_to_anchor=(1.02, 0.42))
    ax.set_title("charge sharing", fontsize=7.5, loc="left")
    panel(ax, "a", x=-0.14)
    P = [
        (axs[0, 1], "peak F1", None, "(200) peak detection"),
        (
            axs[1, 0],
            "orientation error (deg)",
            lambda r: r["orient"]["median"],
            "(200) orientation",
        ),
        (
            axs[1, 1],
            "2D fidelity (r)",
            lambda r: r["fidelity"]["pos"],
            "fidelity to the noiseless pattern",
        ),
    ]
    xm = np.arange(len(METH))
    w = 0.38
    for p, (ax, yl, fn, ttl) in enumerate(P):
        vi = [pk["iid"][d][m]["tuned"]["all"]["f1"] if fn is None else fn(best(iid, d, m)) for m, _ in METH]
        vc = [pk["cs"][d][m]["tuned"]["all"]["f1"] if fn is None else fn(best(cs, d, m)) for m, _ in METH]
        ax.bar(xm - w / 2, vi, w * 0.94, color=C_IID, lw=0, label="independent counts")
        ax.bar(xm + w / 2, vc, w * 0.94, color=C_CS, lw=0, label="charge-sharing detector")
        for xx, v in list(zip(xm - w / 2, vi)) + list(zip(xm + w / 2, vc)):
            ax.text(
                xx,
                v + 0.015 * max(vi + vc),
                ("%.1f" if "deg" in yl else "%.2f") % v,
                ha="center",
                va="bottom",
                fontsize=6,
                rotation=90,
            )
        ax.set_xticks(xm)
        ax.set_xticklabels([l for _, l in METH], fontsize=6.5)
        ax.set_ylabel(yl)
        ax.set_title(ttl, fontsize=7.5, loc="left")
        ax.grid(axis="y", lw=0.3, color="0.88")
        ax.set_axisbelow(True)
        ax.set_ylim(0, max(vi + vc) * 1.3)
        panel(ax, "bcd"[p], x=-0.14)
    axs[0, 1].legend(frameon=False, fontsize=7, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.12))

    save(fig, paths.out("figures", "fig_charge_sharing"))


if __name__ == "__main__":
    main()
