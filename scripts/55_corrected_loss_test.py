"""Quick test: can a loss that knows the charge-sharing covariance restore binomial N2N?

Charge-sharing simulation of 41 at dose 1 (new realisation).  Four trainings of the same 19k network, 2-fold:
  count split           binomial split of the counts, plain MSE (the paper's "N2N binomial"; halves share electrons)
  electron split        the ELECTRONS are split, then each half is charge-shared: independent halves (oracle, upper bound)
  corrected, true rate  count split, loss = |f(a) - b|^2 + 2 <J_f u, v>
  corrected, est. rate  same, the rate of the probes is the Gaussian-smoothed frame itself (no ground truth used)
(u, v) is a synthetic pair of half-noise images with E[v u^T] = Cov(b, a): fake electrons drawn at the local rate,
each with a random sign, charge-shared and count-split exactly as the detector model does.  <J_f u, v> is then an
unbiased estimate of tr(J_f C_ab), the term by which the N2N loss is biased when the halves are correlated.
-> outputs/sim/corrected_loss_test.json     usage: python scripts/55_corrected_loss_test.py [--epochs 30]
"""

import importlib
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np
import torch
from scipy.ndimage import gaussian_filter

from denoise4dstem import sim
from denoise4dstem.benchmark import kfold
from denoise4dstem.config import load_paths
from denoise4dstem.n2n import DEV, Model, Net, predict
from denoise4dstem.noise import flatten
from denoise4dstem.simeval import Scorer, truth_dict, truth_peaks

QS, QD, K, CFD = (
    0.5,
    0.3,
    2,
    0.2,
)  # CFD: density of the fake electrons of the exact term, as a fraction of the rate
m43 = importlib.import_module("43_cs_fit")
SIDE, DIAG = m43.SIDE, m43.DIAG
OFFS = [(d, QS) for d in SIDE] + [(d, QD) for d in DIAG]
NORM = 1 + 4 * QS + 4 * QD


def share(rng, e):
    k = e.copy()
    for d, q in OFFS:
        k += np.roll(rng.binomial(e, q), d, (0, 1))
    return k


def probe(rng, rate_e):
    """(u, v): signed fake electrons, charge-shared and count-split; E[v u^T] = Cov(half b, half a)."""
    u = np.zeros(rate_e.shape)
    v = np.zeros(rate_e.shape)
    for s in (1.0, -1.0):
        e = rng.poisson(rate_e / 2)
        for d, q in [(None, 1.0)] + OFFS:
            t = e if d is None else np.roll(rng.binomial(e, q), d, (0, 1))
            a = rng.binomial(t, 0.5)
            u += s * a
            v += s * (t - a)
    return u, v


def probe_fd(rng, rate_e):
    """Unsigned fake electrons at CFD x the rate: their counts in half a and in half b."""
    da = np.zeros(rate_e.shape)
    db = np.zeros(rate_e.shape)
    e = rng.poisson(CFD * rate_e)
    for d, q in [(None, 1.0)] + OFFS:
        t = e if d is None else np.roll(rng.binomial(e, q), d, (0, 1))
        a = rng.binomial(t, 0.5)
        da += a
        db += t - a
    return da, db


def one_frame(args):
    i, ss, sp, L, bg, kappa = args
    rng = np.random.default_rng(ss)
    P = lambda x: sim.polar(np.asarray(x, np.float32))
    lam = sp.gain[i] * (bg + kappa * sim.signal(sp, L, i))
    e = rng.poisson(lam / NORM)
    ea = rng.binomial(e, 0.5)
    ka, kb = share(rng, ea), share(rng, e - ea)
    k = ka + kb
    h = rng.binomial(k, 0.5)
    out = dict(A=P(h), B=P(k - h), Ao=P(ka), Bo=P(kb), Kc=k.astype(np.uint8), Lc=lam.astype(np.float16))
    for tag, rate in (("t", lam), ("e", np.maximum(gaussian_filter(k.astype(float), 3.0), 0))):
        for j in range(K):
            u, v = probe(rng, rate / NORM)
            out["U%s%d" % (tag, j)], out["V%s%d" % (tag, j)] = P(u), P(v)
    for tag, rate in (
        ("t", lam),
        ("e", np.maximum(gaussian_filter(k.astype(float), 3.0), 0)),
    ):  # after all earlier draws
        out["M" + tag] = P(rate)
        for j in range(K):
            u, v = probe_fd(rng, rate / NORM)
            out["Da%s%d" % (tag, j)], out["Db%s%d" % (tag, j)] = P(u), P(v)
    return i, out


def realise(sp, L, kappa, seed=5511):
    n = len(sp.gain)
    bg = sim.background_cart()
    ss = np.random.SeedSequence(seed).spawn(n)
    D = {}
    with ThreadPoolExecutor(8) as ex:
        for i, o in ex.map(one_frame, [(i, ss[i], sp, L, bg, kappa) for i in range(n)]):
            for k, v in o.items():
                D.setdefault(k, np.empty((n,) + v.shape, v.dtype))[i] = v
    return D


def sd_of(X):
    Y = X - np.median(X, axis=2, keepdims=True)
    return np.maximum(Y.std(axis=(1, 2), keepdims=True), 1e-6)


def train(X, Y, U=None, V=None, MB=None, seed=0, epochs=30, bs=32, lr=2e-3, net_fn=Net):
    """n2n.fit with the optional correction.  U, V: (n, K, nr, nth) probes in the units of X and Y.  MB None: Jacobian
    form 2 <J u, v>.  MB (n, nr, nth), the mean of the target half: exact form for counts,
    (2 / CFD) <f(x + da) - f(x), db - CFD MB>, with (da, db) = (U, V) the two halves of sparse fake electrons.
    """
    torch.manual_seed(seed)
    model = Model(net_fn().to(DEV), "mse", True)
    opt = torch.optim.Adam(model.net.parameters(), lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tx, ty = torch.tensor(X).unsqueeze(1).to(DEV), torch.tensor(Y).unsqueeze(1).to(DEV)
    tu, tv = (torch.tensor(U).to(DEV), torch.tensor(V).to(DEV)) if U is not None else (None, None)
    tm = torch.tensor(MB).unsqueeze(1).to(DEV) if MB is not None else None
    nth = X.shape[-1]
    hist = []
    for _ in range(epochs):
        model.net.train()
        p = torch.randperm(len(tx))
        tot = cor = 0.0
        nb = 0
        for i in range(0, len(tx), bs):
            j = p[i : i + bs].to(DEV)
            sh = int(torch.randint(0, nth, (1,)))
            x, y = torch.roll(tx[j], sh, -1), torch.roll(ty[j], sh, -1)
            if tu is None:
                loss = (model(x) - y).pow(2).mean()
                c = torch.zeros(())
            else:
                q = int(torch.randint(0, tu.shape[1], (1,)))
                u, v = torch.roll(tu[j, q : q + 1], sh, -1), torch.roll(tv[j, q : q + 1], sh, -1)
                if tm is None:
                    out, ju = torch.func.jvp(model, (x,), (u,))
                    c = 2 * (ju * v).mean()
                else:
                    o = model(torch.cat([x, x + u]))
                    out, o2 = o[: len(x)], o[len(x) :]
                    c = (2 / CFD) * ((o2 - out) * (v - CFD * torch.roll(tm[j], sh, -1))).mean()
                loss = (out - y).pow(2).mean() + c
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss)
            cor += float(c)
            nb += 1
        sch.step()
        hist.append((tot / nb, cor / nb))
    model.net.eval()
    return model, hist


class Fresh:
    """Fake electrons drawn on the GPU at every step (never reused), from the Cartesian rate of each frame."""

    def __init__(self, rate_cart: np.ndarray, area=None):
        area = area or sim.AREA
        self.shape = area.shape
        M = area.M.tocoo()
        w = M.data / area.area[M.row]
        self.P = (
            torch.sparse_coo_tensor(np.stack([M.row, M.col]), w, M.shape, dtype=torch.float32)
            .coalesce()
            .to(DEV)
        )
        self.rate_e = torch.tensor(np.asarray(rate_cart, np.float16)).to(
            DEV
        )  # counts per px; / NORM = electrons

    def polar(self, img):
        return (self.P @ img.reshape(len(img), -1).T).T.reshape(len(img), 1, *self.shape)

    def draw(self, j, frac):
        e = torch.poisson(frac * self.rate_e[j].float() / NORM)
        da = torch.zeros_like(e)
        db = torch.zeros_like(e)
        for d, q in [(None, 1.0)] + OFFS:
            t = e if d is None else torch.roll(torch.binomial(e, torch.full_like(e, q)), d, (1, 2))
            a = torch.binomial(t, torch.full_like(t, 0.5))
            da += a
            db += t - a
        return self.polar(da), self.polar(db)

    def signed(self, j):
        a1, b1 = self.draw(j, 0.5)
        a2, b2 = self.draw(j, 0.5)
        return a1 - a2, b1 - b2


def train_fresh(
    XA, XB, sA, sB, Mh, fresh: Fresh, idx, kind="exact", seed=0, epochs=30, bs=32, lr=2e-3, net_fn=Net
):
    """Both directions of every pair, fresh probes at every step.  kind 'exact': (2 / CFD) <f(x + da - CFD m_in) - f(x),
    db - CFD m_tgt> (the input perturbation is re-centred so that fake electrons do not raise the mean level);
    'jac': 2 <J u, v>.  XA, XB flattened halves, sA, sB their scales, Mh the mean of a half (polar counts), all for
    the frames ``idx``."""
    torch.manual_seed(seed)
    model = Model(net_fn().to(DEV), "mse", True)
    opt = torch.optim.Adam(model.net.parameters(), lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    g = (
        lambda v: torch.tensor(np.asarray(v, np.float32))
        .reshape(len(v), 1, *v.shape[-2:] if v.ndim > 2 else (1, 1))
        .to(DEV)
    )
    tA, tB, tsA, tsB, tM, tid = g(XA), g(XB), g(sA), g(sB), g(Mh), torch.tensor(idx).to(DEV)
    nth = XA.shape[-1]
    hist = []
    for _ in range(epochs):
        model.net.train()
        tot = cor = 0.0
        nb = 0
        for swap in (False, True):
            p = torch.randperm(len(tA))
            for i in range(0, len(tA), bs):
                j = p[i : i + bs].to(DEV)
                sh = int(torch.randint(0, nth, (1,)))
                R = lambda v: torch.roll(v, sh, -1)
                x, y, s_in, s_tg = (tB[j], tA[j], tsB[j], tsA[j]) if swap else (tA[j], tB[j], tsA[j], tsB[j])
                x, y = R(x), R(y)
                with torch.no_grad():
                    da, db = fresh.draw(tid[j], CFD) if kind == "exact" else fresh.signed(tid[j])
                    da, db = (db, da) if swap else (da, db)
                    da, db = R(da) / s_in, R(db) / s_tg
                    m_in, m_tg = R(tM[j]) / s_in, R(tM[j]) / s_tg
                if kind == "exact":
                    o = model(torch.cat([x, x + da - CFD * m_in]))
                    out, o2 = o[: len(x)], o[len(x) :]
                    c = (2 / CFD) * ((o2 - out) * (db - CFD * m_tg)).mean()
                else:
                    out, ju = torch.func.jvp(model, (x,), (da,))
                    c = 2 * (ju * db).mean()
                loss = (out - y).pow(2).mean() + c
                opt.zero_grad()
                loss.backward()
                opt.step()
                tot += float(loss)
                cor += float(c)
                nb += 1
        sch.step()
        hist.append((tot / nb, cor / nb))
    model.net.eval()
    return model, hist


def main() -> None:
    a = sys.argv
    t0 = time.time()
    paths = load_paths()
    epochs = int(a[a.index("--epochs") + 1]) if "--epochs" in a else 30
    kappa = json.load(open(paths.out("sim", "full_cs", "setup.json")))["kappa"]
    sp, L = sim.specimen(), sim.load_library()
    sc = Scorer(sim.NR, sim.NTH)
    n = len(sp.gain)
    cache = paths.out("sim", "corrected_loss_frames_v3.npz")
    if cache.exists():
        D = dict(np.load(cache))
    else:
        D = realise(sp, L, kappa)
        np.savez(cache, **D)
    print("realised %.1f min" % ((time.time() - t0) / 60), flush=True)
    A, B = D["A"], D["B"]
    F, nA, nB = flatten(A + B), flatten(A), flatten(B)
    sA, sB = sd_of(A), sd_of(B)
    print(
        "half correlation: count split %.3f, electron split %.3f"
        % (
            np.corrcoef(nA.ravel(), nB.ravel())[0, 1],
            np.corrcoef(flatten(D["Ao"]).ravel(), flatten(D["Bo"]).ravel())[0, 1],
        ),
        flush=True,
    )
    trip = {"X": F, "A": nA, "B": nB}
    sig, bg = sim.truth_polar(sp, L, kappa=kappa)
    truth = truth_dict(sp, sig, bg, 1.0, sc, truth_peaks(sig, sp.present, sc))
    iso = lambda v: (v - np.median(v, -1, keepdims=True)).astype(np.float32)
    fn = paths.out("sim", "corrected_loss_test.json")
    res = json.load(open(fn)) if fn.exists() else {}
    only = a[a.index("--only") + 1].split(";") if "--only" in a else None

    def run(name, X, Y, U=None, V=None, MX=None, MY=None, fresh=None, kind=None, Mh=None):
        if only is not None and name not in only:
            return
        hist = {}
        t1 = time.time()

        def fit(tr, f):
            if fresh is not None:
                m, hist[f] = train_fresh(
                    X[tr], Y[tr], sA[tr], sB[tr], Mh[tr], fresh, tr, kind=kind, seed=f, epochs=epochs
                )
                return lambda v: predict(m, v)
            m, hist[f] = train(
                np.concatenate([X[tr], Y[tr]]),
                np.concatenate([Y[tr], X[tr]]),
                None if U is None else np.concatenate([U[tr], V[tr]]),
                None if U is None else np.concatenate([V[tr], U[tr]]),
                None if MX is None else np.concatenate([MY[tr], MX[tr]]),
                seed=f,
                epochs=epochs,
            )
            return lambda v: predict(m, v)

        o = kfold(n, sim.W, fit, trip)
        r = {}
        np.savez(
            paths.out(
                "sim", "corrected_loss_out_%s.npz" % name.replace(" ", "_").replace(",", "").replace(".", "")
            ),
            X=iso(o["X"]).astype(np.float16),
        )
        for s in (0, 2):
            q = sc.score(iso(o["X"]), iso(o["A"]), iso(o["B"]), s, truth)
            r[str(s)] = dict(
                orient=q["orient"]["median"], f1_200=q["200"]["peak_f1"], fidelity=q["fidelity"]["pos"]
            )
        r["loss_last"], r["corr_last"] = hist[0][-1]
        r["minutes"] = (time.time() - t1) / 60
        res[name] = r
        print(
            "%-22s orient %.2f / %.2f (sigma 0 / 2)   fidelity %.3f   F1(200) %.3f   loss %.4f corr %.4f   (%.1f min)"
            % (
                name,
                r["0"]["orient"],
                r["2"]["orient"],
                r["0"]["fidelity"],
                r["2"]["f1_200"],
                r["loss_last"],
                r["corr_last"],
                (time.time() - t0) / 60,
            ),
            flush=True,
        )
        json.dump(res, open(fn, "w"), indent=1, default=float)

    q = sc.score(F, nA, nB, 2, truth)
    print("Flattened sigma 2: orient %.2f" % q["orient"]["median"], flush=True)
    run("count split", nA, nB)
    run("electron split", flatten(D["Ao"]), flatten(D["Bo"]))
    for tag, name in (("t", "corrected, true rate"), ("e", "corrected, est. rate")):
        U = np.stack([D["U%s%d" % (tag, j)] for j in range(K)], 1) / sA[:, None]
        V = np.stack([D["V%s%d" % (tag, j)] for j in range(K)], 1) / sB[:, None]
        run(name, nA, nB, U, V)
    for tag, name in (("t", "exact, true rate"), ("e", "exact, est. rate")):
        U = np.stack([D["Da%s%d" % (tag, j)] for j in range(K)], 1) / sA[:, None]
        V = np.stack([D["Db%s%d" % (tag, j)] for j in range(K)], 1) / sB[:, None]
        run(name, nA, nB, U, V, D["M" + tag] / 2 / sA, D["M" + tag] / 2 / sB)
    from scipy.ndimage import gaussian_filter1d

    est = D["Kc"].astype(np.float32)
    est = gaussian_filter1d(gaussian_filter1d(est, 3.0, 1), 3.0, 2)  # per-frame 2D Gaussian, sigma 3 px
    for rate, Mh, tag in ((D["Lc"], D["Mt"] / 2, "true rate"), (est, D["Me"] / 2, "est. rate")):
        if only is not None and not any(tag in o_ for o_ in only):
            continue
        fr = Fresh(rate)
        run("exact v2, " + tag, nA, nB, fresh=fr, kind="exact", Mh=Mh)
        run("Jacobian v2, " + tag, nA, nB, fresh=fr, kind="jac", Mh=Mh)
        del fr
        torch.cuda.empty_cache()
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
