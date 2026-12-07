"""Reviewer checks of the blind-patch network on the charge-sharing simulation (one GPU job at a time).

  patch      is the gain from the patch or from the larger network?  Patch sizes 1x1 (a plain blind spot) .. 7x7 on the
             same network and data (the paper's charge-sharing set, dose 1).
  seeds      error bars: two further noise realisations (and training seeds) of the dose-1 set.
  strength   how much charge sharing is too much?  The sharing probabilities scaled by 0.25 / 0.5 / 0.75; half
             correlation of the polar halves against the gain of count-split N2N and of the blind patch.
  inject     what does the blind patch do to a feature it cannot predict?  A sharp spot at a random azimuth, at a radius
             without reflections, in 20 % of the frames: half of them with its Friedel partner, half without.  Scored by
             how well the spot is told from spot-free frames (AUC), its local correlation with the truth, and the
             "ghost" at the position of an absent partner.
-> outputs/sim/reviewer.json            usage: python scripts/61_reviewer.py --exp patch,seeds,strength,inject [--partner] [--amp x | --counts 3.5,10 --radius 55]
"""

import importlib
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np
from scipy.ndimage import gaussian_filter

from denoise4dstem import sim
from denoise4dstem.benchmark import kfold
from denoise4dstem.config import load_paths
from denoise4dstem.methods import run_all
from denoise4dstem.n2n import BigNet
from denoise4dstem.noise import flatten
from denoise4dstem.simeval import Scorer, auc, truth_dict, truth_peaks

m56 = importlib.import_module("56_cs_candidates")
m41 = importlib.import_module("41_charge_sharing")
m60 = importlib.import_module("60_blind_patch_variants")
cs_counts = m41.cs_counts
SIG = (0, 1, 2, 3, 4, 5)
T0 = time.time()
iso = lambda v: (v - np.median(v, -1, keepdims=True)).astype(np.float32)
say = lambda *s: print(*s, "(%.1f min)" % ((time.time() - T0) / 60), flush=True)


def denoise(d, name, seed=0):
    """-> (X, XA, XB) flattened polar outputs of one method on one realisation."""
    if name.startswith("Blind"):
        trip = {"X": flatten(d["A"] + d["B"]), "A": flatten(d["A"]), "B": flatten(d["B"])}
        if "partner" in name:
            fit = lambda tr, f: m60.train_patch(trip["X"][tr], True, seed=f + 10 * seed)
        else:
            hr, ht = [(int(x) - 1) // 2 for x in name.split()[-1].split("x")]
            fit = lambda tr, f: m56.train_patch(trip["X"][tr], hr, ht, seed=f + 10 * seed, net_fn=BigNet)
        o = kfold(len(d["A"]), sim.W, fit, trip)
        return iso(o["X"]), iso(o["A"]), iso(o["B"])
    M, _ = run_all(d["A"], d["B"], sim.W, X2=d.get("X2"), only=[name], log=lambda s: None, seed=seed)
    return M[name]


def scores(sc, trip, truth):
    r = {}
    for s in SIG:
        q = sc.score(*trip, s, truth)
        r[str(s)] = dict(
            orient=q["orient"]["median"], f1_200=q["200"]["peak_f1"], fidelity=q["fidelity"]["pos"]
        )
    return r


def half_corr(d):
    """Correlation of the noise of the two halves, from the independent second exposure X2 (same mean as A + B)."""
    a, b = d["A"] - d["X2"] / 2, d["B"] - d["X2"] / 2
    s1, s2 = float((a * b).mean()), float(((a * a).mean() + (b * b).mean()) / 2)
    return (3 * s1 - s2) / (3 * s2 - s1)


class Store:
    def __init__(self, fn):
        self.fn = fn
        self.res = json.load(open(fn)) if fn.exists() else {}

    def has(self, *k):
        r = self.res
        for x in k:
            if x not in r:
                return False
            r = r[x]
        return True

    def put(self, v, *k):
        r = self.res
        for x in k[:-1]:
            r = r.setdefault(x, {})
        r[k[-1]] = v
        json.dump(self.res, open(self.fn, "w"), indent=1, default=float)


def run_set(st, exp, label, d, methods, sc, truth, seed=0):
    for m in methods:
        if st.has(exp, label, m):
            continue
        r = scores(sc, denoise(d, m, seed), truth)
        st.put(r, exp, label, m)
        say(
            "%s | %s | %-22s orient %s  fid %.3f  F1 %.3f"
            % (
                exp,
                label,
                m,
                " ".join("%.2f" % r[str(s)]["orient"] for s in SIG),
                r["0"]["fidelity"],
                max(r[str(s)]["f1_200"] for s in SIG),
            )
        )


def inject(st, sp, L, kappa, partner_net, scale=1.0, counts=None, radius=None):
    """counts: peak of the spot in counts (else scale x the median reflection peak); radius: px (else the radius with the least signal)."""
    key = (
        "inject c%g r%g" % (counts, radius) if counts else "inject" if scale == 1.0 else "inject x%g" % scale
    )
    rng = np.random.default_rng(4242)
    bg = sim.background_cart()
    n = len(sp.gain)
    S = bg.shape[0]
    c0 = sim.C0
    sig, _ = sim.truth_polar(sp, L, kappa=kappa)
    prof = sig[sp.present].mean((0, 2))
    rr = np.arange(sim.NR)
    ok = (rr >= 8) & (rr <= sim.NR - 10)
    r0 = int(rr[ok][np.argmin(prof[ok])])
    R0 = sim.RMIN + r0  # radius with the least signal
    if radius:
        r0 = int(round(radius - sim.RMIN))
        R0 = sim.RMIN + r0
    amp = (
        counts
        if counts
        else scale
        * float(np.median([(kappa * sim.signal(sp, L, i)).max() for i in np.flatnonzero(sp.present)[::20]]))
    )
    kind = np.zeros(n, int)
    pick = rng.permutation(n)[: n // 5]
    kind[pick[::2]] = 2
    kind[pick[1::2]] = 1  # 2 pair, 1 single
    th = rng.uniform(0, 2 * np.pi, n)
    yy, xx = np.mgrid[:S, :S]
    spot = lambda t: amp * np.exp(
        -((xx - c0 - R0 * np.cos(t)) ** 2 + (yy - c0 - R0 * np.sin(t)) ** 2) / (2 * 1.5**2)
    )
    d = {k: np.empty((n, sim.NR, sim.NTH), np.float32) for k in ("A", "B", "X2")}
    T = np.zeros((n, sim.NR, sim.NTH), np.float32)
    for i in range(n):
        add = 0
        if kind[i]:
            add = spot(th[i])
            T[i] = sim.polar(add.astype(np.float32))
            if kind[i] == 2:
                add = add + spot(th[i] + np.pi)
        lam = sp.gain[i] * (bg + kappa * sim.signal(sp, L, i) + add)
        k = cs_counts(rng, lam, m41.QS, m41.QD)
        h = rng.binomial(k, 0.5)
        d["A"][i], d["B"][i] = sim.polar(h.astype(np.float32)), sim.polar((k - h).astype(np.float32))
        d["X2"][i] = sim.polar(cs_counts(rng, lam, m41.QS, m41.QD).astype(np.float32))
    say("inject: realised, radius bin %d, amplitude %.2f counts" % (r0, amp))
    pos = np.array(
        [
            np.unravel_index(T[i].argmax(), T[i].shape) if kind[i] else (r0, int(rng.integers(sim.NTH)))
            for i in range(n)
        ]
    )
    nth = sim.NTH
    win = lambda O, i, dt, h: O[i][pos[i, 0] - h : pos[i, 0] + h + 1][
        :, (pos[i, 1] + dt + np.arange(-h, h + 1)) % nth
    ]
    methods = (
        ["Flattened", "Flattened + Gaussian", "N2N binomial"]
        + ([] if counts else ["N2N binomial, big"])
        + ["Blind patch 7x3"]
        + (["Blind patch partner"] if partner_net else [])
    )
    for m in methods:
        if st.has(key, m):
            continue
        if m == "Flattened + Gaussian":
            O = gaussian_filter(flatten(d["A"] + d["B"]), (0, 1.5, 1.5), mode=("nearest", "nearest", "wrap"))
        else:
            O = denoise(d, m)[0]
        con = np.array(
            [win(O, i, 0, 1).mean() - win(O, i, nth // 4, 1).mean() for i in range(n)]
        )  # spot against 90 deg away
        gho = np.array(
            [win(O, i, nth // 2, 1).mean() - win(O, i, nth // 4, 1).mean() for i in range(n)]
        )  # partner position
        cor = np.array(
            [
                np.corrcoef(win(O, i, 0, 4).ravel(), win(T, i, 0, 4).ravel())[0, 1] if kind[i] else np.nan
                for i in range(n)
            ]
        )
        r = dict(
            auc_pair=auc(con[kind == 2], con[kind == 0]),
            auc_single=auc(con[kind == 1], con[kind == 0]),
            corr_pair=float(np.nanmedian(cor[kind == 2])),
            corr_single=float(np.nanmedian(cor[kind == 1])),
            ghost_auc_single=auc(gho[kind == 1], gho[kind == 0]),
            ghost_over_spot=float(np.median(gho[kind == 1]) / max(np.median(con[kind == 1]), 1e-9)),
        )
        st.put(r, key, m)
        say("%s | %-22s %s" % (key, m, "  ".join("%s %.3f" % kv for kv in r.items())))
        np.savez(
            st.fn.parent
            / ("%s_%s.npz" % (key.replace(" ", "_"), m.replace(" ", "_").replace(",", "").replace("+", ""))),
            O=O[kind > 0][:60].astype(np.float16),
            T=T[kind > 0][:60].astype(np.float16),
            kind=kind[kind > 0][:60],
            pos=pos[kind > 0][:60],
            F=flatten(d["A"] + d["B"])[kind > 0][:60].astype(np.float16),
        )


def main() -> None:
    a = sys.argv
    paths = load_paths()
    exps = a[a.index("--exp") + 1].split(",")
    partner = "--partner" in a
    sp, L = sim.specimen(), sim.load_library()
    sc = Scorer(sim.NR, sim.NTH)
    st = Store(paths.out("sim", "reviewer.json"))
    kappa = json.load(open(paths.out("sim", "full_cs", "setup.json")))["kappa"]
    sig, bg = sim.truth_polar(sp, L, kappa=kappa)
    tp = truth_peaks(sig, sp.present, sc)
    truth = truth_dict(sp, sig, bg, 1.0, sc, tp)
    blind = ["Blind patch 7x3"] + (["Blind patch partner"] if partner else [])
    if "patch" in exps:
        d = m41.realise(sp, L, 1.0, 1011, kappa)
        say("patch: realised")
        run_set(
            st,
            "patch",
            "cs d1",
            d,
            ["Blind patch %s" % p for p in ("1x1", "3x1", "3x3", "5x3", "7x3", "7x5", "7x7")],
            sc,
            truth,
        )
    if "seeds" in exps:
        for k, seed in enumerate((2011, 3011), 1):
            d = m41.realise(sp, L, 1.0, seed, kappa)
            say("seeds: realised", seed)
            run_set(
                st,
                "seeds",
                "seed %d" % seed,
                d,
                ["Flattened", "N2N binomial", "N2N scan-to-scan"] + blind,
                sc,
                truth,
                seed=k,
            )
    if "strength" in exps:
        q0 = (m41.QS, m41.QD)
        for s in (0.25, 0.5, 0.75, 1.0):
            m41.QS, m41.QD = s * q0[0], s * q0[1]
            d = m41.realise(sp, L, 1.0, 1011, kappa)
            lab = "x%.2f" % s
            if not st.has("strength", lab, "half_corr"):
                st.put(half_corr(d), "strength", lab, "half_corr")
            say("strength %s: half correlation %.3f" % (lab, st.res["strength"][lab]["half_corr"]))
            run_set(
                st, "strength", lab, d, ["Flattened", "N2N binomial", "N2N binomial, big"] + blind, sc, truth
            )
        m41.QS, m41.QD = q0
    if "inject" in exps:
        opt = lambda k: float(a[a.index(k) + 1]) if k in a else None
        for c in [float(x) for x in a[a.index("--counts") + 1].split(",")] if "--counts" in a else [None]:
            inject(st, sp, L, kappa, partner, opt("--amp") or 1.0, c, opt("--radius"))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
