"""Every denoiser on the multislice ground-truth data sets, six doses (2 x scan 1 down to 1/16, ~the TCNF level).

Per dose: Poisson exposure 1 (binomial halves) + an independent exposure 2 (scan-to-scan target) of the same
specimen (sim.py); every method of methods.py, 2-fold by scan-row parity; Gaussian post-filter sigma 0..5 for
flattening, 0..2 for the rest; scored against the truth (simeval.py).
-> outputs/sim/sim_benchmark.json   {dose: {"method|sigma": metrics}}       (written after every method)
   outputs/sim/frames_d<dose>.npz   showcase frames of every method (flattened polar, no post-filter) and the
                                    per-frame (200) azimuth / window heights of every method|sigma
   outputs/sim/truth.npz            specimen maps and the showcase frames' noiseless patterns
usage: python scripts/31_sim_benchmark.py [--doses 1,0.25] [--only "PCA;NMF"]
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from denoise4dstem import sim
from denoise4dstem.config import load_paths
from denoise4dstem.methods import ALL, run_all
from denoise4dstem.simeval import Scorer, truth_dict, truth_peaks

ORDER = (1.0, 0.25, 0.0625, 2.0, 0.5, 0.125)
SIGMAS = {"Flattened": (0, 1, 2, 3, 4, 5)}


def showcase(sp) -> np.ndarray:
    rng = np.random.default_rng(5)
    n = len(sp.present)
    single = sp.present & np.isnan(sp.alpha[:, 1])
    amp = sp.amp[:, 0]
    cross = np.flatnonzero(~np.isnan(sp.alpha[:, 1]))
    med = np.flatnonzero(
        single & (amp > np.quantile(amp[single], 0.4)) & (amp < np.quantile(amp[single], 0.6))
    )
    weak = np.flatnonzero(single & (amp < np.quantile(amp[single], 0.2)))
    strong = np.flatnonzero(single & (amp > np.quantile(amp[single], 0.85)))
    return np.array(
        [
            rng.choice(strong),
            rng.choice(med),
            rng.choice(med),
            rng.choice(weak),
            rng.choice(cross),
            rng.choice(cross),
            rng.choice(np.flatnonzero(~sp.present)),
        ]
    )


def main() -> None:
    a = sys.argv
    doses = [float(x) for x in a[a.index("--doses") + 1].split(",")] if "--doses" in a else list(ORDER)
    only = a[a.index("--only") + 1].split(";") if "--only" in a else list(ALL)
    paths = load_paths()
    fn = paths.out("sim", "sim_benchmark.json")
    out = json.load(open(fn)) if fn.exists() else {}
    sp, L = sim.specimen(), sim.load_library()
    sc = Scorer(sim.NR, sim.NTH)
    sig, bg = sim.truth_polar(sp, L)
    show = showcase(sp)
    tp = truth_peaks(sig, sp.present, sc)
    np.savez(
        paths.out("sim", "truth.npz"),
        present=sp.present,
        alpha=sp.alpha,
        amp=sp.amp,
        lib=sp.lib,
        gain=sp.gain,
        H=sim.H,
        W=sim.W,
        show=show,
        sig_show=sig[show],
        bg_show=bg[show],
        kappa=sim.KAPPA,
        tpeaks=tp[0],
        az200=tp[1],
    )
    for dose in doses:
        t0 = time.time()
        key = "%g" % dose
        d = sim.realise(sp, L, dose, seed=int(1000 * dose) + 11)
        truth = truth_dict(sp, sig, bg, dose, sc, tp)
        ffn = paths.out("sim", "frames_d%s.npz" % key)
        frames = dict(np.load(ffn)) if ffn.exists() else {}
        frames.update(noisy_A=d["A"][show], noisy_B=d["B"][show])
        for name in only:
            if "--resume" in a and "%s|0" % name in out.get(key, {}):
                continue
            M, P = run_all(
                d["A"], d["B"], sim.W, X2=d["X2"], only=[name], log=lambda s: print(key, s, flush=True)
            )
            if name not in M:
                continue
            X, XA, XB = M.pop(name)
            frames["out|" + name] = X[show].astype(np.float32)
            full = paths.out("sim", "full")
            full.mkdir(exist_ok=True)  # every output, for rescoring without retraining
            np.savez(
                full / ("d%s_%s.npz" % (key, name.replace(" ", "_").replace(",", ""))),
                X=X.astype(np.float16),
                XA=XA.astype(np.float16),
                XB=XB.astype(np.float16),
            )
            for s in SIGMAS.get(name, (0, 1, 2)):
                r = sc.score(X, XA, XB, s, truth, keep_frames=True)
                fr = r.pop("_frames")
                for k, v in fr.items():
                    frames["%s|%s|%g" % (k, name, s)] = v.astype(
                        np.float16 if k in ("norm", "PK") else np.float32
                    )
                r["params"] = {k: v for k, v in P.items()}
                out.setdefault(key, {})["%s|%g" % (name, s)] = r
                print(
                    "%s %s|%g  F1(200) %.3f  rec %.3f  prec %.3f  F1(110) %.3f  orient %.1f  fid %.3f  fa_er %.3f/%.3f  (%.1f min)"
                    % (
                        key,
                        name,
                        s,
                        r["200"]["peak_f1"],
                        r["200"]["peak_recall"],
                        r["200"]["peak_precision"],
                        r["110"]["peak_f1"],
                        r["orient"]["median"],
                        r["fidelity"]["pos"],
                        r["200"]["fa_emptyring"],
                        r["110"]["fa_emptyring"],
                        (time.time() - t0) / 60,
                    ),
                    flush=True,
                )
            json.dump(out, open(fn, "w"), indent=1, default=float)
            np.savez(ffn, **frames)
            del X, XA, XB, M
        print("dose", key, "done %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
