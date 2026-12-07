"""The blind-patch network (56, larger network, strictly single-frame fill) on the paper's simulation data sets: the same
realisations as 31 (independent counts) and 41 (charge sharing), so its numbers sit next to the other methods'.
-> outputs/sim/full/d<dose>_Blind_patch.npz or outputs/sim/full_cs/..., outputs/sim/blind_patch_sim.json
usage: python scripts/58_blind_patch_sim.py [--doses 1,0.25] [--sets cs,iid] [--patch 7x3]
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
from denoise4dstem.benchmark import kfold
from denoise4dstem.config import load_paths
from denoise4dstem.n2n import BigNet
from denoise4dstem.noise import flatten
from denoise4dstem.simeval import Scorer, truth_dict, truth_peaks

m56 = importlib.import_module("56_cs_candidates")
m41 = importlib.import_module("41_charge_sharing")
SIG = (0, 1, 2, 3, 4, 5)


def main() -> None:
    a = sys.argv
    t0 = time.time()
    paths = load_paths()
    doses = [float(x) for x in a[a.index("--doses") + 1].split(",")] if "--doses" in a else [1.0, 0.25]
    sets = a[a.index("--sets") + 1].split(",") if "--sets" in a else ["cs", "iid"]
    hr, ht = [(int(x) - 1) // 2 for x in (a[a.index("--patch") + 1] if "--patch" in a else "7x3").split("x")]
    sp, L = sim.specimen(), sim.load_library()
    sc = Scorer(sim.NR, sim.NTH)
    n = len(sp.gain)
    fn = paths.out("sim", "blind_patch_sim.json")
    res = json.load(open(fn)) if fn.exists() else {}
    iso = lambda v: (v - np.median(v, -1, keepdims=True)).astype(np.float32)
    for tag in sets:
        kappa = (
            json.load(open(paths.out("sim", "full_cs", "setup.json")))["kappa"] if tag == "cs" else sim.KAPPA
        )
        sig, bg = sim.truth_polar(sp, L, kappa=kappa)
        tp = truth_peaks(sig, sp.present, sc)
        for dose in doses:
            key = "%g" % dose
            seed = int(1000 * dose) + 11
            d = m41.realise(sp, L, dose, seed, kappa) if tag == "cs" else sim.realise(sp, L, dose, seed)
            trip = {"X": flatten(d["A"] + d["B"]), "A": flatten(d["A"]), "B": flatten(d["B"])}
            o = kfold(
                n, sim.W, lambda tr, f: m56.train_patch(trip["X"][tr], hr, ht, seed=f, net_fn=BigNet), trip
            )
            X, XA, XB = iso(o["X"]), iso(o["A"]), iso(o["B"])
            np.savez(
                paths.out("sim", "full_cs" if tag == "cs" else "full", "d%s_Blind_patch.npz" % key),
                X=X.astype(np.float16),
                XA=XA.astype(np.float16),
                XB=XB.astype(np.float16),
            )
            truth = truth_dict(sp, sig, bg, dose, sc, tp)
            r = {}
            for s in SIG:
                q = sc.score(X, XA, XB, s, truth)
                r[str(s)] = dict(
                    orient=q["orient"]["median"], f1_200=q["200"]["peak_f1"], fidelity=q["fidelity"]["pos"]
                )
            res.setdefault(tag, {})[key] = r
            json.dump(res, open(fn, "w"), indent=1, default=float)
            print(
                "%s dose %s  orient %s   fidelity(0) %.3f   F1(200) best %.3f   (%.1f min)"
                % (
                    tag,
                    key,
                    " ".join("%.2f" % r[str(s)]["orient"] for s in SIG),
                    r["0"]["fidelity"],
                    max(r[str(s)]["f1_200"] for s in SIG),
                    (time.time() - t0) / 60,
                ),
                flush=True,
            )
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
