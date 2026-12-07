"""Fit a charge-sharing model to the real detector statistics measured by tools/charge_sharing.py.

Model (each electron touches distinct pixels, as on a Medipix3): an electron at pixel p gives one count in p and, with
probability q_side, one count in each of its 4 edge neighbours and, with probability q_diag, in each of its 4 corner
neighbours.  Electrons per pixel ~ Poisson(lam / (1 + 4 q_side + 4 q_diag)), so the mean counts are unchanged.
Target: scan 1 (outputs/tools_check/charge_sharing_scan01_clean_frames.json).  -> outputs/tools_check/cs_fit.json
"""

import json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np
from denoise4dstem import sim
from charge_sharing import measure

SIDE = [(-1, 0), (1, 0), (0, -1), (0, 1)]
DIAG = [(-1, -1), (-1, 1), (1, -1), (1, 1)]


def cs_counts(rng, lam, qs, qd):
    e = rng.poisson(lam / (1 + 4 * qs + 4 * qd))
    k = e.copy()
    for dirs, q in ((SIDE, qs), (DIAG, qd)):
        if q > 0:
            for d in dirs:
                k += np.roll(rng.binomial(e, q), d, (0, 1))
    return k


def frames(qs, qd, n=240, seed=3):
    sp, L = sim.specimen(), sim.load_library()
    bg = sim.background_cart()
    rng = np.random.default_rng(seed)
    return np.stack(
        [cs_counts(rng, sp.gain[i] * (bg + sim.KAPPA * sim.signal(sp, L, i)), qs, qd) for i in range(n)]
    )


if __name__ == "__main__":
    out_dir = Path(__file__).resolve().parents[1] / "outputs" / "tools_check"
    real = json.load(open(out_dir / "charge_sharing_scan01_clean_frames.json"))
    tgt = np.array([real["pixel_corr"], real["half_corr"]["2"], real["half_corr"]["4"]])
    print("target pixel/2x2/4x4", tgt.round(3), flush=True)
    res = []
    for qs in (0.2, 0.3, 0.4, 0.5):
        for qd in (0.0, 0.1, 0.2):
            r = measure(frames(qs, qd), 200, log=lambda s: None)
            v = np.array([r["pixel_corr"], r["half_corr"][2], r["half_corr"][4]])
            err = float(np.sum((v - tgt) ** 2))
            res.append(dict(qs=qs, qd=qd, stats=v.tolist(), half8=r["half_corr"][8], err=err))
            print(
                "qs %.1f qd %.1f  pixel %.3f 2x2 %.3f 4x4 %.3f 8x8 %.3f  err %.4f"
                % (qs, qd, *v, r["half_corr"][8], err),
                flush=True,
            )
    best = min(res, key=lambda d: d["err"])
    print("best", best)
    json.dump(dict(target=tgt.tolist(), grid=res, best=best), open(out_dir / "cs_fit.json", "w"), indent=1)
