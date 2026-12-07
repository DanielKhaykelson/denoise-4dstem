"""Rescore every saved simulation output (outputs/sim/<dir>, written by 31 / 41) with the current simeval: the same
post-filter grid (sigma 0..5) for EVERY method, median re-centring, one-to-one peak matching, corrected empty-ring
area.  No retraining.
-> outputs/sim/<out>.json, <frames>_d*.npz (PK / az / fid / the / norm per method|sigma)
usage: python scripts/44_rescore_sim.py [--doses 1,0.25] [--cs]     (--cs: the charge-sharing data set of 41)
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from denoise4dstem import sim
from denoise4dstem.config import load_paths
from denoise4dstem.methods import ALL
from denoise4dstem.simeval import Scorer, truth_dict, truth_peaks

SIG = (0, 1, 2, 3, 4, 5)


def main() -> None:
    a = sys.argv
    paths = load_paths()
    cs = "--cs" in a
    fn = paths.out("sim", "charge_sharing_benchmark.json" if cs else "sim_benchmark.json")
    full, fpre = ("full_cs", "frames_cs") if cs else ("full", "frames")
    old = json.load(open(fn)) if fn.exists() else {}
    kappa = json.load(open(paths.out("sim", "full_cs", "setup.json")))["kappa"] if cs else sim.KAPPA
    doses = (
        a[a.index("--doses") + 1].split(",")
        if "--doses" in a
        else (
            sorted(
                {f.name.split("_")[0][1:] for f in paths.out("sim", full, "x").parent.glob("d*_*.npz")},
                key=float,
                reverse=True,
            )
        )
    )
    out = {d: v for d, v in old.items() if d not in doses}
    sp, L = sim.specimen(), sim.load_library()
    sc = Scorer(sim.NR, sim.NTH)
    sig, bg = sim.truth_polar(sp, L, kappa=kappa)
    tp = truth_peaks(sig, sp.present, sc)
    t0 = time.time()
    for d in doses:
        truth = truth_dict(sp, sig, bg, float(d), sc, tp)
        ffn = paths.out("sim", "%s_d%s.npz" % (fpre, d))
        frames = (
            {
                k: v
                for k, v in np.load(ffn).items()
                if k.split("|")[0] not in ("PK", "az", "fid", "the", "norm")
            }
            if ffn.exists()
            else {}
        )
        for name in ALL:
            f = paths.out("sim", full, "d%s_%s.npz" % (d, name.replace(" ", "_").replace(",", "")))
            if not f.exists():
                continue
            Z = np.load(f)
            X, XA, XB = (Z[k].astype(np.float32) for k in ("X", "XA", "XB"))
            par = next((v.get("params") for k, v in old.get(d, {}).items() if k.split("|")[0] == name), None)
            for s in SIG:
                r = sc.score(X, XA, XB, s, truth, keep_frames=True)
                fr = r.pop("_frames")
                for k, v in fr.items():
                    frames["%s|%s|%g" % (k, name, s)] = v.astype(
                        np.float16 if k in ("norm", "PK") else np.float32
                    )
                r["params"] = par
                out.setdefault(d, {})["%s|%g" % (name, s)] = r
            b = max((out[d]["%s|%g" % (name, s)] for s in SIG), key=lambda r: r["200"]["peak_f1"])
            print(
                "%s %-22s F1 %.3f (rec %.3f prec %.3f)  orient %.2f  fid %.3f  fa_er %.3f  (%.1f min)"
                % (
                    d,
                    name,
                    b["200"]["peak_f1"],
                    b["200"]["peak_recall"],
                    b["200"]["peak_precision"],
                    b["orient"]["median"],
                    b["fidelity"]["pos"],
                    b["200"]["fa_emptyring"],
                    (time.time() - t0) / 60,
                ),
                flush=True,
            )
            json.dump(out, open(fn, "w"), indent=1, default=float)
        np.savez(ffn, **frames)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
