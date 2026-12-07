"""Real-sample maps for every method and scan, from the saved outputs (outputs/real_full, written by
32_real_benchmark.py; no retraining).  Each method at the post-filter that maximised its (200) detection.

Per position: (1-10)/(110) and (200) peak heights with the 1 % empty-ring thresholds (exactly as in evaluate), the
(200) c2 azimuth and amplitude, and the azimuth from each binomial half.  All scans registered to the scan-1 raster
(scan01_index; flyback columns were removed at ingest).
Also: scan-to-scan reproducibility of the (200) azimuth, scan 1 vs scan 2 at positions detected in both (an
independent exposure of the same position; damage between them is real, so this is an upper bound on the error).
-> outputs/real_maps.npz, outputs/real_maps.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from denoise4dstem.benchmark import FP, NULL, scan01_index
from denoise4dstem.config import DOSE_SCANS, dataset, load_paths
from denoise4dstem.detect import detect, null_rate, ring_windows, threshold_first
from denoise4dstem.filters import masked_gaussian
from denoise4dstem.geometry import Cart
from denoise4dstem.methods import ALL
from denoise4dstem.orientation import axis_deg
from denoise4dstem.simeval import recentre

H0, W0 = 50, 48
wrap = lambda a: np.minimum(np.abs(a) % 180, 180 - np.abs(a) % 180)


def fields(name, X, XA, XB, s):
    ds = dataset(name)
    nr, nth = X.shape[1:]
    rmin = float(ds.rmin)
    rmax = int(min(rmin + nr - 2, 94))
    C = Cart(rmin, nr, nth, rmax)
    R = C.r
    valid = ~C.out & (R >= rmin + 3) & (R <= min(rmax, rmin + nr - 2) - 2)
    win = ring_windows(R, {"110": ds.r110, "200": ds.r200}, valid=valid)
    nullm = (R >= NULL[0]) & (R <= NULL[1]) & valid
    E = np.exp(-2j * C.theta)[win["200"]]
    post = masked_gaussian(~C.out, s)
    n = len(X)
    X, XA, XB = recentre(X), recentre(XA), recentre(XB)
    c2, pa, pb = np.zeros(n, complex), np.zeros(n), np.zeros(n)

    def grab(i, im, norm):
        c2[i] = (im[win["200"]] * E).sum()
        pa[i] = axis_deg((post(C(XA[i]))[win["200"]] * E).sum())
        pb[i] = axis_deg((post(C(XB[i]))[win["200"]] * E).sum())

    nullh = []
    d = detect(
        X, XA, XB, post, C, R, C.out, win, nullm, valid=valid, ts=np.zeros(1), on_image=grab, null_out=nullh
    )
    nh = np.sort(np.concatenate(nullh))
    ts = np.linspace(min(nh[0], 0), nh[-1] + 1, 4001)
    lam = null_rate(nh, int(nullm.sum()), n, ts)
    th = {
        k: threshold_first(lam, ts, d.area[k] / 2, FP) for k in win
    }  # /2: Friedel-averaged, every maximum counted twice
    return dict(
        h110=d.heights["110"],
        h200=d.heights["200"],
        th110=th["110"],
        th200=th["200"],
        az=axis_deg(c2),
        amp=np.abs(c2),
        azA=pa,
        azB=pb,
    )


def main() -> None:
    paths = load_paths()
    res = json.load(open(paths.out("real_benchmark.json")))
    out, js = {}, {}
    for name in DOSE_SCANS:
        ds = dataset(name)
        idx = scan01_index(name, ds.W)
        ok = idx >= 0
        for m in ALL:
            fn = paths.out("real_full", "%s_%s.npz" % (name, m.replace(" ", "_").replace(",", "")))
            if not fn.exists():
                continue
            c = {k: v for k, v in res[name].items() if k.split("|")[0] == m}
            s = float(max(c, key=lambda q: c[q]["det200"]).split("|")[1])
            Z = np.load(fn)
            f = fields(name, *(Z[k].astype(np.float32) for k in ("X", "XA", "XB")), s)
            for k, v in f.items():
                if np.ndim(v):
                    g = np.full(H0 * W0, np.nan)
                    g[ok] = v[idx[ok]]
                    out["%s|%s|%s" % (name, m, k)] = g.reshape(H0, W0)
                else:
                    out["%s|%s|%s" % (name, m, k)] = v
            d2, d1 = f["h200"] > f["th200"], f["h110"] > f["th110"]
            js.setdefault(name, {})[m] = dict(
                sigma=s, det200=float(d2.mean()), det110=float(d1.mean()), both=float((d2 & d1).mean())
            )
            print(name, m, js[name][m], flush=True)
    # Scan-to-scan reproducibility of the (200) azimuth between consecutive scans: independent exposures (no shared
    # electrons, so unaffected by charge sharing).  Damage between scans is real, so this is an upper bound on the
    # error, the same for every method.  Three position sets: detected by the method in both scans ("own"), detected
    # by the conventional analysis in both scans ("common": the same positions for every method), and all positions.
    det = lambda k: out[k + "h200"] > out[k + "th200"]
    # (scan01, scan03) is added for N2N scan-to-scan: its scan-1 model was trained with scan 2 as target, so scan 1 vs
    # scan 2 is not independent for it; scan 3's model saw scans 3 and 4 only.
    for a, b in list(zip(DOSE_SCANS[:-1], DOSE_SCANS[1:])) + [("scan01", "scan03")]:
        fa, fb = "%s|Flattened|" % a, "%s|Flattened|" % b
        common = det(fa) & det(fb)
        for m in ALL:
            k1, k2 = "%s|%s|" % (a, m), "%s|%s|" % (b, m)
            if k1 + "az" not in out or k2 + "az" not in out:
                continue
            e = wrap(out[k1 + "az"] - out[k2 + "az"])
            both = det(k1) & det(k2)
            fin = np.isfinite(e)
            med = lambda q: float(np.median(e[q & fin])) if (q & fin).any() else float("nan")
            r = dict(
                n_both=int(both.sum()),
                median_dphi=med(both),
                within_10deg=float((e[both & fin] <= 10).mean()) if both.any() else float("nan"),
                n_common=int(common.sum()),
                median_dphi_common=med(common),
                median_dphi_all=med(fin),
            )
            js.setdefault("%s_vs_%s" % (a, b), {})[m] = r
            if (a, b) == ("scan01", "scan02"):
                js.setdefault("scan1_vs_scan2", {})[m] = r
            print(a, b, m, {k: round(v, 2) for k, v in r.items()}, flush=True)
    np.savez_compressed(paths.out("real_maps.npz"), **out)
    json.dump(js, open(paths.out("real_maps.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
