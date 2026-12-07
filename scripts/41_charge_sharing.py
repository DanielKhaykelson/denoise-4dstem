"""Does detector charge sharing remove N2N's advantage?  The simulation benchmark (31) with a charge-sharing detector.

Detector model (fitted to scan 1 by scripts/43_cs_fit.py with tools/charge_sharing.py): every electron gives one count
in its pixel and, independently, one count in each edge neighbour with probability QS and in each corner neighbour
with probability QD.  Electrons per pixel ~ Poisson(lam / (1 + 4 QS + 4 QD)), so the mean pattern is unchanged; a
pixel never receives two counts from one electron (the real 1x1 half correlation is 0.00).  QS = 0.5, QD = 0.3
reproduce scan 1: neighbouring-pixel correlation 0.38 (real 0.39), half correlation after 2x2 / 4x4 binning
0.34 / 0.52 (real 0.34 / 0.53).

The signal scale KAPPA is re-tuned so that flattening + Gaussian 3 detects (200) in the same fraction of crystalline
frames as in 31 (61 %): the conventional analysis is equally hard in both data sets, and the question is what the
denoisers add.  Same specimen, seeds, methods and 2-fold protocol as 31; an independent second exposure is the
scan-to-scan target (it shares no electrons with the first).
-> outputs/sim/full_cs/d<dose>_<method>.npz (outputs) and setup.json; score with  44_rescore_sim.py --cs
usage: python scripts/41_charge_sharing.py [--doses 1,0.5,0.25] [--only "Flattened;N2N binomial"] [--calibrate]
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

from denoise4dstem import sim
from denoise4dstem.config import load_paths
from denoise4dstem.methods import run_all
from denoise4dstem.noise import flatten
from denoise4dstem.simeval import Scorer, truth_dict

QS, QD = 0.5, 0.3
METHODS = (
    "Flattened",
    "N2N binomial",
    "N2N binomial, big",
    "N2N neighbours",
    "N2N scan-to-scan",
    "Noise2Void",
    "NLM",
    "PCA",
)
cs_counts = importlib.import_module("43_cs_fit").cs_counts


def realise(sp, L, dose, seed, kappa):
    """As sim.realise (same draw order: exposure 1, binomial split, exposure 2) with the charge-sharing detector."""
    rng = np.random.default_rng(seed)
    bg = sim.background_cart()
    n = len(sp.gain)
    out = {k: np.empty((n, sim.NR, sim.NTH), np.float32) for k in ("A", "B", "X2")}
    for i in range(n):
        lam = dose * sp.gain[i] * (bg + kappa * sim.signal(sp, L, i))
        k = cs_counts(rng, lam, QS, QD)
        h = rng.binomial(k, 0.5)
        out["A"][i], out["B"][i] = sim.polar(h.astype(np.float32)), sim.polar((k - h).astype(np.float32))
        out["X2"][i] = sim.polar(cs_counts(rng, lam, QS, QD).astype(np.float32))
    return out


def calibrate(sp, L, sc, target):
    sig1, bg = sim.truth_polar(sp, L, kappa=1.0)
    rec = {}
    for kappa in (1.5 * sim.KAPPA, 2.0 * sim.KAPPA, 2.6 * sim.KAPPA):
        d = realise(sp, L, 1.0, 1, kappa)
        r = sc.score(
            flatten(d["A"] + d["B"]),
            flatten(d["A"]),
            flatten(d["B"]),
            3.0,
            truth_dict(sp, kappa * sig1, bg, 1.0, sc),
        )
        rec[kappa] = r["200"]["recall_frame"]
        print("kappa %.0f det200 %.3f" % (kappa, rec[kappa]), flush=True)
    k = np.array(sorted(rec))
    v = np.array([rec[x] for x in k])
    return float(np.exp(np.interp(target, v, np.log(k)))), rec


def main() -> None:
    a = sys.argv
    t0 = time.time()
    paths = load_paths()
    full = paths.out("sim", "full_cs", "x").parent
    doses = [float(x) for x in a[a.index("--doses") + 1].split(",")] if "--doses" in a else [1.0, 0.5, 0.25]
    only = a[a.index("--only") + 1].split(";") if "--only" in a else list(METHODS)
    sp, L = sim.specimen(), sim.load_library()
    sc = Scorer(sim.NR, sim.NTH)
    sf = full / "setup.json"
    if "--calibrate" in a or not sf.exists():
        target = json.load(open(sim.KAPPA_FILE))["target"]
        kappa, rec = calibrate(sp, L, sc, target)
        json.dump(
            dict(
                model="one count per touched pixel",
                qs=QS,
                qd=QD,
                kappa=kappa,
                kappa_iid=sim.KAPPA,
                target=target,
                grid={str(k): v for k, v in rec.items()},
            ),
            open(sf, "w"),
            indent=1,
        )
    kappa = json.load(open(sf))["kappa"]
    print("kappa %.0f (independent noise: %.0f)" % (kappa, sim.KAPPA), flush=True)
    for dose in doses:
        key = "%g" % dose
        d = realise(sp, L, dose, int(1000 * dose) + 11, kappa)
        print(key, "realised %.1f min" % ((time.time() - t0) / 60), flush=True)
        for name in only:
            f = full / ("d%s_%s.npz" % (key, name.replace(" ", "_").replace(",", "")))
            if f.exists() and "--redo" not in a:
                continue
            M, _ = run_all(
                d["A"],
                d["B"],
                sim.W,
                X2=d["X2"],
                only=[name],
                log=lambda s: print(key, s, "(%.1f min)" % ((time.time() - t0) / 60), flush=True),
            )
            if name in M:
                X, XA, XB = M.pop(name)
                np.savez(f, X=X.astype(np.float16), XA=XA.astype(np.float16), XB=XB.astype(np.float16))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
