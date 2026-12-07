"""Two checks on the real scans 1 and 2 (scan 2 = independent repeat, drift (0, -1)).
A. Direction where detection is certain.  Direction = phase of the 2nd azimuthal Fourier coefficient of the ring band
   (r +- 5 px), no post-filter.  Median |scan 1 - scan 2| over (i) all positions and (ii) the positions where the
   CONVENTIONAL pattern passes the window Rose test (SNR >= 5, 77_rose.py, 0% false in simulation) in both scans.
B. The interface between the two wall layers.  For each layer (arc azimuth 154 and 54 deg) the (200) arc intensity is
   the +-12 deg window on that azimuth minus the mean of the two windows midway between the layers; noise from the
   difference of those two midway windows.  Reported: positions where BOTH layers pass SNR >= 5 (overlap), how well scan
   2 reproduces that set, and per scan column a logistic fit of the upper-layer share against the row (boundary row y0,
   width w), with the scan 1 - scan 2 scatter of y0.
-> outputs/direction_interface.json, outputs/direction_interface.npz     usage: python scripts/84_direction_and_interface.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
from scipy.optimize import curve_fit

from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import dataset, load_paths

H, W, HALF, WIN = 50, 48, 5, 20.0
TOP, BULK = 154.0, 54.0
METH = (("Flattened", "conventional"), ("N2N_binomial", "binomial N2N"), ("Blind_patch", "blind patch"))
dd = lambda a, b: np.abs((a - b + 90) % 180 - 90)


def on_raster(paths, s, m, shift):
    """polar stack on the scan-1 raster (H*W, nr, nth), NaN where there is no frame."""
    idx = scan01_index(s, dataset(s).W)
    yy, xx = np.mgrid[0:H, 0:W]
    y2, x2 = yy + shift[0], xx + shift[1]
    ok = (y2 >= 0) & (y2 < H) & (x2 >= 0) & (x2 < W)
    fr = np.where(ok, idx[np.clip(y2, 0, H - 1) * W + np.clip(x2, 0, W - 1)], -1).ravel()
    X = np.load(paths.out("real_full", "%s_%s.npz" % (s, m)))["X"].astype(np.float32)
    out = np.full((H * W,) + X.shape[1:], np.nan, np.float32)
    out[fr >= 0] = X[fr[fr >= 0]]
    return out


def folded(X, k):
    p = X[:, k - HALF : k + HALF + 1].mean(1)
    n = p.shape[-1]
    return 0.5 * (p[:, : n // 2] + p[:, n // 2 :])


def win(p, centre, half):
    th = np.arange(p.shape[-1]) * (180.0 / p.shape[-1])
    c = np.broadcast_to(np.asarray(centre, float), (len(p),))
    m = dd(th[None], c[:, None]) <= half
    return (p * m).sum(1) / m.sum(1)


def mad(v):
    v = v[np.isfinite(v)]
    return 1.4826 * np.median(np.abs(v - np.median(v)))


def logistic(y, y0, w, lo, hi):
    return lo + (hi - lo) / (1 + np.exp((y - y0) / w))


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    K = {"200": int(round(ds.r200 - ds.rmin)), "110": int(round(ds.r110 - ds.rmin))}
    S = {(s, m): on_raster(paths, s, m, sh) for s, sh in (("scan01", (0, 0)), ("scan02", (0, -1))) for m, _ in METH}
    # arcs for the Rose test: neighbour-averaged conventional (200) direction of scan 1, centre left out
    p0 = folded(S[("scan01", "Flattened")], K["200"])
    c2 = np.fft.rfft(np.concatenate([p0, p0], 1), axis=-1)[:, 2].reshape(H, W)
    pad = np.pad(c2, 2, mode="constant")
    arc = ((-np.degrees(np.angle(sum(pad[i : i + H, j : j + W] for i in range(5) for j in range(5)) - c2)) / 2) % 180).ravel()
    out = {}
    print("A. direction, median |scan 1 - scan 2| (deg)")
    det = {}
    for ring in ("200", "110"):
        ok = np.ones(H * W, bool)
        for s in ("scan01", "scan02"):
            p = folded(S[(s, "Flattened")], K[ring])
            snr = (win(p, arc, WIN) - win(p, arc + 90, WIN)) / mad(win(p, arc + 45, WIN) - win(p, arc - 45, WIN))
            ok &= snr >= 5
        det[ring] = ok
    for ring in ("200", "110"):
        for m, lab in METH:
            az = []
            for s in ("scan01", "scan02"):
                p = folded(S[(s, m)], K[ring])
                az.append((-np.degrees(np.angle(np.fft.rfft(np.concatenate([p, p], 1), axis=-1)[:, 2])) / 2) % 180)
            d = dd(az[0], az[1])
            fin = np.isfinite(d)
            row = dict(all=float(np.median(d[fin])), detected=float(np.median(d[fin & det[ring]])), n_detected=int((fin & det[ring]).sum()),
                       within5_detected=float(100 * (d[fin & det[ring]] <= 5).mean()))
            out["direction|%s|%s" % (ring, lab)] = row
            print("  (%s) %-13s all %.1f | conventional-detected in both scans (n=%d) %.1f, within 5 deg %.0f%%" % (ring, lab, row["all"], row["n_detected"], row["detected"], row["within5_detected"]))
    print("B. interface")
    maps = {}
    for m, lab in METH:
        res = {}
        for s in ("scan01", "scan02"):
            p = folded(S[(s, m)], K["200"])
            b0, b1 = win(p, (TOP + BULK) / 2, 12), win(p, (TOP + BULK) / 2 + 90, 12)
            sig = mad(b0 - b1) * np.sqrt(0.75)
            a, b = win(p, TOP, 12) - 0.5 * (b0 + b1), win(p, BULK, 12) - 0.5 * (b0 + b1)
            share = np.clip(a, 0, None) / np.where(np.clip(a, 0, None) + np.clip(b, 0, None) > 0, np.clip(a, 0, None) + np.clip(b, 0, None), np.nan)
            both = ((a / sig >= 5) & (b / sig >= 5)).reshape(H, W)
            y0, w = np.full(W, np.nan), np.full(W, np.nan)
            sh = share.reshape(H, W)
            for c in range(W):
                v = sh[:, c]
                f = np.isfinite(v)
                if f.sum() < 20:
                    continue
                try:
                    q, _ = curve_fit(logistic, np.arange(H)[f], v[f], p0=(8, 1.0, 0.1, 0.9), bounds=((0, 0.05, 0, 0.5), (30, 10, 0.5, 1)))
                    y0[c], w[c] = q[0], q[1]
                except Exception:
                    pass
            res[s] = (both, y0, w, sh)
            maps["%s|%s|both" % (s, m)], maps["%s|%s|share" % (s, m)] = both, sh
            maps["%s|%s|y0" % (s, m)], maps["%s|%s|w" % (s, m)] = y0, w
        a, b = res["scan01"], res["scan02"]
        f = np.isfinite(a[1]) & np.isfinite(b[1])
        row = dict(both1=int(a[0].sum()), both2=int(b[0].sum()), both_common=int((a[0] & b[0]).sum()),
                   y0_rms=float(np.sqrt(np.mean((a[1][f] - b[1][f]) ** 2))), y0_r=float(np.corrcoef(a[1][f], b[1][f])[0, 1]),
                   width_1090_scan1=float(4.39 * np.nanmedian(a[2])), width_1090_scan2=float(4.39 * np.nanmedian(b[2])))
        out["interface|%s" % lab] = row
        print("  %-13s both layers SNR>=5: scan 1 %d, scan 2 %d, common %d | boundary row y0: scan1-scan2 rms %.2f rows, r %.2f | 10-90%% width %.1f / %.1f rows" % (
            lab, row["both1"], row["both2"], row["both_common"], row["y0_rms"], row["y0_r"], row["width_1090_scan1"], row["width_1090_scan2"]))
    json.dump(out, open(paths.out("direction_interface.json"), "w"), indent=1)
    np.savez(paths.out("direction_interface.npz"), **maps)


if __name__ == "__main__":
    main()
