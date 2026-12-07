"""Every denoiser of methods.py on every scan of the dose series, scored with benchmark.evaluate (empty-ring false
alarms on a data-spanning threshold grid, per-half orientation + shuffled control).  Same code path as the
simulation benchmark (31_sim_benchmark.py).  Scan-to-scan target: the next scan at the same position (scan 06 ->
scan 05), matched in scan-01 coordinates.
-> outputs/real_benchmark.json          {scan: {"method|sigma": metrics, "_params": ...}}   (after every method)
   outputs/real_frames_<scan>.npz        showcase frames (FRAMES, scan-01 coordinates) of every method
usage: python scripts/32_real_benchmark.py [scan01 ...] [--only "PCA,NMF"]
"""

import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from denoise4dstem.benchmark import evaluate, scan01_index
from denoise4dstem.config import DOSE_SCANS, dataset, load_paths
from denoise4dstem.data import load_halves
from denoise4dstem.methods import ALL, run_all

FRAMES = [1789, 2133, 95, 2048, 1294, 113]  # fig2: 99/90/75/50/25/5th percentile of the scan-01 (200) z
SIGMAS = {"Flattened": (0, 1, 2, 3, 4)}


def main() -> None:
    a = sys.argv
    only = (
        (lambda s: s.split(";" if ";" in s else ","))(a[a.index("--only") + 1])
        if "--only" in a
        else list(ALL)
    )
    scans = [x for x in a[1:] if x.startswith("scan")] or DOSE_SCANS
    paths = load_paths()
    fn = paths.out("real_benchmark.json")
    out = json.load(open(fn)) if fn.exists() else {}
    for name in scans:
        t0 = time.time()
        ds = dataset(name)
        A, B = load_halves(paths, ds)
        n = len(A)
        nxt = DOSE_SCANS[DOSE_SCANS.index(name) + 1] if name != DOSE_SCANS[-1] else DOSE_SCANS[-2]
        An, Bn = load_halves(paths, dataset(nxt))
        Xn = An + Bn
        del An, Bn
        ia, ib = scan01_index(name, ds.W), scan01_index(nxt, dataset(nxt).W)
        X2 = np.zeros_like(A)
        ok = np.zeros(n, bool)
        m = (ia >= 0) & (ib >= 0)
        X2[ia[m]] = Xn[ib[m]]
        ok[ia[m]] = True
        del Xn
        show = [ia[f] for f in FRAMES if ia[f] >= 0]
        ffn = paths.out("real_frames_%s.npz" % name)
        frames = dict(np.load(ffn)) if ffn.exists() else {}
        frames["index"] = np.array(show)
        for meth in only:
            M, P = run_all(A, B, ds.W, X2=X2, X2_ok=ok, only=[meth], log=lambda s: print(name, s, flush=True))
            if meth not in M:
                continue
            frames["out|" + meth] = M[meth][0][show].astype(np.float32)
            full = paths.out("real_full")
            full.mkdir(exist_ok=True)  # every output, for rescoring without retraining
            np.savez(
                full / ("%s_%s.npz" % (name, meth.replace(" ", "_").replace(",", ""))),
                **{k: v.astype(np.float16) for k, v in zip(("X", "XA", "XB"), M[meth])},
            )
            res = evaluate(
                name,
                M,
                SIGMAS,
                default=(0, 1, 2),
                log=lambda s: print(s, "(%.1f min)" % ((time.time() - t0) / 60), flush=True),
            )
            out.setdefault(name, {}).update(res)
            out[name].setdefault("_params", {}).update(P)
            json.dump(out, open(fn, "w"), indent=1, default=float)
            np.savez(ffn, **frames)
            del M
        print(name, "done %.1f min" % ((time.time() - t0) / 60), flush=True)


if __name__ == "__main__":
    main()
