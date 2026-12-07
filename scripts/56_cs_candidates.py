"""Candidates for making N2N robust to charge sharing, on the charge-sharing simulation (frames of 55, dose 1).

  exact, c=<x>            the exact correction term of 55 with fake-electron density x (0.2 in 55)
  big, count split        222k-parameter network, plain binomial N2N
  big, electron split     same, oracle split
  big, exact              same, exact correction term (rate estimated from the frame)
  blind patch RxT         no split at all: the full frame predicts each pixel from its surroundings with an R x T (r x theta)
                          patch around the pixel hidden (charge sharing only correlates pixels a few px apart), trained
                          and applied J-invariantly (every pixel is predicted with its patch hidden)
Everything 2-fold by scan row, scored as 55 (direction error at sigma 0, fidelity).
-> outputs/sim/corrected_loss_test.json (same file as 55)     usage: python scripts/56_cs_candidates.py [--only "a;b"]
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
from scipy.ndimage import gaussian_filter1d

from denoise4dstem import sim
from denoise4dstem.benchmark import kfold
from denoise4dstem.config import load_paths
from denoise4dstem.n2n import DEV, BigNet, Model, Net, predict
from denoise4dstem.noise import flatten
from denoise4dstem.simeval import Scorer, truth_dict, truth_peaks

m55 = importlib.import_module("55_corrected_loss_test")
STRIDE = 8
DONOR = "rotated frame"
TAG = "v3"
_OLD = (
    "frame"  # what a hidden pixel is replaced with: "frame" (v2) or "theta" (v1, results named without "v2")
)


def hide(x, oy, ox, hr, ht):
    """Hide a (2 hr + 1) x (2 ht + 1) patch around every grid point (offset oy, ox; stride STRIDE): each hidden pixel
    takes the value of the pixel at the same radius 2 ht + 2 .. 2 ht + 9 theta bins away.  -> (input, centre mask).
    """
    b, c, h, w = x.shape
    m = torch.zeros(1, 1, h, w, dtype=torch.bool, device=x.device)
    cen = torch.zeros_like(m)
    for dy in range(-hr, hr + 1):
        yy = torch.arange(oy + dy, h, STRIDE, device=x.device)
        yy = yy[yy >= 0]
        for dx in range(-ht, ht + 1):
            xx = torch.arange(ox + dx, w + ox + dx, STRIDE, device=x.device) % w
            m[..., yy[:, None], xx[None, :]] = True
            if dy == 0 and dx == 0:
                cen[..., yy[:, None], xx[None, :]] = True
    if (
        DONOR == "theta"
    ):  # v1: same frame, shifted in theta.  LEAKS for a large receptive field: at a shift of STRIDE
        sh = int(torch.randint(2 * ht + 2, 2 * ht + 10, (1,))) * (
            1 if torch.rand(1) < 0.5 else -1
        )  # a hidden patch is copied into the next one
        return torch.where(m, torch.roll(x, sh, -1), x), cen
    if (
        DONOR == "frame"
    ):  # v2: the same pixels of the next frame of the batch.  At inference that is the neighbouring
        return (
            torch.where(m, torch.roll(x, 1, 0), x),
            cen,
        )  # probe position, whose signal resembles the target's
    # v3: another frame of the batch, turned by a random angle: right noise statistics, no information on the target
    return torch.where(m, torch.roll(torch.roll(x, 1, 0), int(torch.randint(0, w, (1,))), -1), x), cen


def train_patch(X, hr, ht, seed=0, epochs=30, bs=32, lr=2e-3, net_fn=Net):
    torch.manual_seed(seed)
    model = Model(net_fn().to(DEV), "mse", True)
    opt = torch.optim.Adam(model.net.parameters(), lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tx = torch.tensor(X).unsqueeze(1).to(DEV)
    nth = X.shape[-1]
    for _ in range(epochs):
        model.net.train()
        p = torch.randperm(len(tx))
        for _rep in range(4):  # 4 mask offsets per frame and epoch
            for i in range(0, len(tx), bs):
                x = torch.roll(tx[p[i : i + bs].to(DEV)], int(torch.randint(0, nth, (1,))), -1)
                xin, cen = hide(
                    x, int(torch.randint(0, STRIDE, (1,))), int(torch.randint(0, STRIDE, (1,))), hr, ht
                )
                loss = ((model(xin) - x).pow(2) * cen).sum() / (cen.sum() * len(x))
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
                for oy in range(STRIDE):
                    for ox in range(STRIDE):
                        xin, cen = hide(x, oy, ox, hr, ht)
                        o = torch.where(cen, model(xin), o)
                out[i : i + bsz] = o[:, 0].cpu().numpy()
        return out

    return apply


def main() -> None:
    a = sys.argv
    t0 = time.time()
    paths = load_paths()
    only = a[a.index("--only") + 1].split(";") if "--only" in a else None
    kappa = json.load(open(paths.out("sim", "full_cs", "setup.json")))["kappa"]
    sp, L = sim.specimen(), sim.load_library()
    sc = Scorer(sim.NR, sim.NTH)
    n = len(sp.gain)
    D = np.load(paths.out("sim", "corrected_loss_frames_v3.npz"))
    A, B = D["A"], D["B"]
    F, nA, nB = flatten(A + B), flatten(A), flatten(B)
    sA, sB = m55.sd_of(A), m55.sd_of(B)
    trip = {"X": F, "A": nA, "B": nB}
    sig, bg = sim.truth_polar(sp, L, kappa=kappa)
    truth = truth_dict(sp, sig, bg, 1.0, sc, truth_peaks(sig, sp.present, sc))
    iso = lambda v: (v - np.median(v, -1, keepdims=True)).astype(np.float32)
    fn = paths.out("sim", "corrected_loss_test.json")
    est = D["Kc"].astype(np.float32)
    est = gaussian_filter1d(gaussian_filter1d(est, 3.0, 1), 3.0, 2)
    Mh = D["Me"] / 2
    fresh = m55.Fresh(est)
    del est

    def run(name, fit):
        if only is not None and name not in only:
            return
        t1 = time.time()
        o = kfold(n, sim.W, fit, trip)
        r = {}
        np.savez(
            paths.out(
                "sim",
                "corrected_loss_out_%s.npz"
                % name.replace(" ", "_").replace(",", "").replace(".", "").replace("=", ""),
            ),
            X=iso(o["X"]).astype(np.float16),
        )
        for s in (0, 2):
            q = sc.score(iso(o["X"]), iso(o["A"]), iso(o["B"]), s, truth)
            r[str(s)] = dict(
                orient=q["orient"]["median"], f1_200=q["200"]["peak_f1"], fidelity=q["fidelity"]["pos"]
            )
        r["minutes"] = (time.time() - t1) / 60
        res = json.load(open(fn))
        res[name] = r
        json.dump(res, open(fn, "w"), indent=1, default=float)
        print(
            "%-22s orient %.2f / %.2f (sigma 0 / 2)   fidelity %.3f / %.3f   F1(200) %.3f   (%.1f min)"
            % (
                name,
                r["0"]["orient"],
                r["2"]["orient"],
                r["0"]["fidelity"],
                r["2"]["fidelity"],
                r["2"]["f1_200"],
                (time.time() - t0) / 60,
            ),
            flush=True,
        )

    P = lambda mod: (lambda v: predict(mod, v))
    sym = lambda X, Y, tr: (np.concatenate([X[tr], Y[tr]]), np.concatenate([Y[tr], X[tr]]))

    def exact(c, net_fn=Net):
        def fit(tr, f):
            m55.CFD = c
            return P(
                m55.train_fresh(
                    nA[tr], nB[tr], sA[tr], sB[tr], Mh[tr], fresh, tr, kind="exact", seed=f, net_fn=net_fn
                )[0]
            )

        return fit

    for hr, ht in ((2, 1), (3, 1), (2, 2)):
        run(
            "blind patch %s %dx%d" % (TAG, 2 * hr + 1, 2 * ht + 1),
            lambda tr, f, hr=hr, ht=ht: train_patch(F[tr], hr, ht, seed=f),
        )
        run(
            "big, blind patch %s %dx%d" % (TAG, 2 * hr + 1, 2 * ht + 1),
            lambda tr, f, hr=hr, ht=ht: train_patch(F[tr], hr, ht, seed=f, net_fn=BigNet),
        )
    if only is None:
        return
    for hr, ht in ((2, 2), (3, 2), (1, 1)):  # v1 names (theta donor): rerun only with DONOR = "theta"
        run(
            "blind patch %dx%d" % (2 * hr + 1, 2 * ht + 1),
            lambda tr, f, hr=hr, ht=ht: train_patch(F[tr], hr, ht, seed=f),
        )
    run("exact, c=0.1", exact(0.1))
    run("exact, c=0.4", exact(0.4))
    run("big, count split", lambda tr, f: P(m55.train(*sym(nA, nB, tr), seed=f, net_fn=BigNet)[0]))
    oA, oB = flatten(D["Ao"]), flatten(D["Bo"])
    run("big, electron split", lambda tr, f: P(m55.train(*sym(oA, oB, tr), seed=f, net_fn=BigNet)[0]))
    run("big, exact", exact(0.2, BigNet))
    run("big, blind patch 5x5", lambda tr, f: train_patch(F[tr], 2, 2, seed=f, net_fn=BigNet))
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
