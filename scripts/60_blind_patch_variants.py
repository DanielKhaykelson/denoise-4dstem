"""Two questions on the blind-patch network (56/58), on the paper's charge-sharing simulation:

  raw       is the flattening needed?  Train on the unflattened polar frame (each frame divided by its mean only), flatten
            the OUTPUT for scoring (as "N2N binomial, Poisson" does).
  partner   can the Friedel partner be used?  Second input channel = the frame turned by 180 deg, never hidden, so the
            partner of every hidden pixel is visible.  The even projection of the output is switched off: it would average
            the prediction at p with the one at p + 180 deg, which sees p itself through the partner channel (a leak).
-> outputs/sim/blind_patch_variants.json, outputs/sim/full_cs/d<dose>_Blind_patch_<variant>.npz
usage: python scripts/60_blind_patch_variants.py [--only raw,partner,raw+partner] [--dose 1] [--set cs]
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
import torch

from denoise4dstem import sim
from denoise4dstem.benchmark import kfold
from denoise4dstem.config import load_paths
from denoise4dstem.n2n import DEV, BigNet, Model
from denoise4dstem.noise import flatten
from denoise4dstem.simeval import Scorer, truth_dict, truth_peaks

m56 = importlib.import_module("56_cs_candidates")
m41 = importlib.import_module("41_charge_sharing")
SIG = (0, 1, 2, 3, 4, 5)
HR, HT = 3, 1
S = m56.STRIDE


def train_patch(X, partner, seed=0, epochs=30, bs=32, lr=2e-3):
    torch.manual_seed(seed)
    model = Model(BigNet(cin=2 if partner else 1).to(DEV), "mse", not partner)
    opt = torch.optim.Adam(model.net.parameters(), lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tx = torch.tensor(X).unsqueeze(1).to(DEV)
    nth = X.shape[-1]
    inp = lambda xin, x: torch.cat([xin, torch.roll(x, nth // 2, -1)], 1) if partner else xin
    for _ in range(epochs):
        model.net.train()
        p = torch.randperm(len(tx))
        for _rep in range(4):
            for i in range(0, len(tx), bs):
                x = torch.roll(tx[p[i : i + bs].to(DEV)], int(torch.randint(0, nth, (1,))), -1)
                xin, cen = m56.hide(x, int(torch.randint(0, S, (1,))), int(torch.randint(0, S, (1,))), HR, HT)
                loss = ((model(inp(xin, x)) - x).pow(2) * cen).sum() / (cen.sum() * len(x))
                opt.zero_grad()
                loss.backward()
                opt.step()
        sch.step()
    model.net.eval()

    def apply(V, bsz=128):
        out = np.zeros(V.shape, np.float32)
        with torch.no_grad():
            for i in range(0, len(V), bsz):
                x = torch.tensor(V[i : i + bsz]).unsqueeze(1).to(DEV)
                o = torch.zeros_like(x)
                for oy in range(S):
                    for ox in range(S):
                        xin, cen = m56.hide(x, oy, ox, HR, HT)
                        o = torch.where(cen, model(inp(xin, x)), o)
                out[i : i + bsz] = o[:, 0].cpu().numpy()
        return out

    return apply


def main() -> None:
    a = sys.argv
    t0 = time.time()
    paths = load_paths()
    only = a[a.index("--only") + 1].split(",") if "--only" in a else ["raw", "partner", "raw+partner"]
    dose = float(a[a.index("--dose") + 1]) if "--dose" in a else 1.0
    tag = a[a.index("--set") + 1] if "--set" in a else "cs"
    sp, L = sim.specimen(), sim.load_library()
    sc = Scorer(sim.NR, sim.NTH)
    n = len(sp.gain)
    kappa = json.load(open(paths.out("sim", "full_cs", "setup.json")))["kappa"] if tag == "cs" else sim.KAPPA
    sig, bg = sim.truth_polar(sp, L, kappa=kappa)
    tp = truth_peaks(sig, sp.present, sc)
    truth = truth_dict(sp, sig, bg, dose, sc, tp)
    seed = int(1000 * dose) + 11
    d = m41.realise(sp, L, dose, seed, kappa) if tag == "cs" else sim.realise(sp, L, dose, seed)
    fn = paths.out("sim", "blind_patch_variants.json")
    res = json.load(open(fn)) if fn.exists() else {}
    iso = lambda v: (v - np.median(v, -1, keepdims=True)).astype(np.float32)
    lvl = lambda v: (v / np.maximum(v.mean(axis=(1, 2), keepdims=True), 1e-6)).astype(
        np.float32
    )  # scale only: the ring background stays
    for name in only:
        raw, partner = "raw" in name, "partner" in name
        pre = lvl if raw else flatten
        trip = {"X": pre(d["A"] + d["B"]), "A": pre(d["A"]), "B": pre(d["B"])}
        o = kfold(n, sim.W, lambda tr, f: train_patch(trip["X"][tr], partner, seed=f), trip)
        post = (lambda v: iso(flatten(v))) if raw else iso
        X, XA, XB = post(o["X"]), post(o["A"]), post(o["B"])
        np.savez(
            paths.out(
                "sim",
                "full_cs" if tag == "cs" else "full",
                "d%g_Blind_patch_%s.npz" % (dose, name.replace("+", "_")),
            ),
            X=X.astype(np.float16),
            XA=XA.astype(np.float16),
            XB=XB.astype(np.float16),
        )
        r = {}
        for s in SIG:
            q = sc.score(X, XA, XB, s, truth)
            r[str(s)] = dict(
                orient=q["orient"]["median"], f1_200=q["200"]["peak_f1"], fidelity=q["fidelity"]["pos"]
            )
        res.setdefault(tag, {}).setdefault("%g" % dose, {})[name] = r
        json.dump(res, open(fn, "w"), indent=1, default=float)
        print(
            "%s dose %g  %-12s orient %s   fidelity(0) %.3f   F1(200) best %.3f   (%.1f min)"
            % (
                tag,
                dose,
                name,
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
