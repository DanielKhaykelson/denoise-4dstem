"""Scoring against ground truth (simulated data sets, sim.py).

The detector is the one used on the real data: polar -> Friedel-averaged Cartesian -> post-filter -> divided by the
noise SD of each 1-px ring (half differences of the same method) -> 5x5 local maxima >= 3 px inside the annulus.
Differences from the real-data scoring, all made possible by knowing the truth:
  * the threshold of each ring window is the 99th percentile of the window maximum over the TRUE NEGATIVES
    (amorphous-only frames): exactly 1 % false alarms for every method, whatever it does to the noise.  The
    empty-ring rule used on real data is also evaluated, and its actual false-alarm rate is reported
    (``fa_emptyring``): it is honest only when the method does not borrow structure from other frames;
  * the empty-ring rate counts every maximum of the Friedel-averaged image twice (once per half-plane), so the
    window area that goes with it is the HALF-plane window (v3 used the full area: thresholds were at ~0.5 %);
  * detections are matched one-to-one to true peaks (v3 counted several maxima on one arc as several hits);
  * every output is re-centred on its azimuthal median first (``recentre``);
  * peaks are scored as peaks: a detected maximum (above threshold, in the ring window, one half-plane since the
    image is Friedel-averaged) is CORRECT if it lies within TOL deg of a TRUE PEAK, i.e. a local maximum of the
    frame's noiseless crystalline signal in that window reaching >= 30 % of the window maximum (a library column's
    arc is not centred exactly on the nominal fibril direction: offsets sd 4-6 deg; crossings give two arcs);
  * orientation error = |c2 azimuth of the (200) window - c2 azimuth of the noiseless signal| on single-population
    crystalline frames;
  * fidelity = Pearson correlation, over the annulus, between the method's Cartesian output and the flattened
    noiseless pattern (median over crystalline frames).
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np

from .detect import local_maxima, null_rate, pool, ring_windows, threshold_first
from .filters import masked_gaussian
from .geometry import Cart
from .noise import flatten, noise_norm
from .sim import R110, R200, RMIN

TOL = 12.0
NPK = 6  # candidate maxima kept per window and frame (for rescoring)
FA = 0.01
NULL = (74, 86)


def recentre(X: np.ndarray) -> np.ndarray:
    """Subtract the azimuthal median at each radius: the SAME zero level for every method (flattening leaves the
    median at zero; network outputs are saved with their azimuthal mean removed, which sits above the background on a
    frame with arcs and lowered their peak heights relative to flattening)."""
    return X - np.median(X, axis=-1, keepdims=True)


def match(d: np.ndarray, tr: np.ndarray, tol: float):
    """One-to-one greedy matching of detected to true azimuths within tol -> list of matched distances.  A second
    maximum on an already matched arc is a false detection."""
    if not len(d) or not len(tr):
        return []
    D = wrap(d[:, None] - tr[None, :])
    out = []
    while D.size and np.nanmin(D) <= tol:
        i, j = np.unravel_index(np.nanargmin(D), D.shape)
        out.append(float(D[i, j]))
        D[i, :] = np.nan
        D[:, j] = np.nan
        if np.isnan(D).all():
            break
    return out


def wrap(d):
    """Absolute difference of two axial directions in degrees (0 to 90)."""
    d = np.abs(d) % 180
    return np.minimum(d, 180 - d)


def auc(pos: np.ndarray, neg: np.ndarray) -> float:
    """Area under the ROC curve: probability that a positive scores above a negative."""
    r = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((r[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


class Scorer:
    """Scores denoised simulated frames against the noiseless truth (orientation, fidelity, peaks)."""

    def __init__(self, nr: int, nth: int):
        self.C = C = Cart(RMIN, nr, nth, 94)
        R = C.r
        self.valid = ~C.out & (R >= RMIN + 3) & (R <= 92)
        half = (C.theta >= 0) & (C.theta < np.pi)
        self.win = {
            k: w & half for k, w in ring_windows(R, {"110": R110, "200": R200}, valid=self.valid).items()
        }  # detect.WINDOW
        self.null = (R >= NULL[0]) & (R <= NULL[1]) & self.valid
        self.ring = np.round(R).astype(int)
        self.tdeg = np.degrees(C.theta) % 180
        self.E2 = np.exp(2j * C.theta)
        self.w200 = np.abs(R - R200) <= 3
        self.R = R

    def truth_cart(self, Tflat: np.ndarray) -> np.ndarray:
        """Noiseless polar frames on the Cartesian grid."""
        return np.stack([self.C(t) for t in Tflat])

    def score(self, X, XA, XB, sigma: float, truth: dict, keep_frames: bool = False) -> dict:
        """Run the detector on one method's output, then ``metrics``."""
        C, post = self.C, masked_gaussian(~self.C.out, sigma)
        n = len(X)
        X, XA, XB = recentre(X), recentre(XA), recentre(XB)
        sub = np.random.default_rng(0).choice(n, min(600, n), replace=False)
        norm = noise_norm(
            np.stack(list(pool().map(lambda i: post(C(XA[i])) - post(C(XB[i])), sub))), self.ring, C.out
        )
        PK = np.full((n, 2, NPK, 2), np.nan, np.float32)  # [frame, ring, rank, (height, theta)]
        az = np.zeros(n)
        fid = np.full(n, np.nan)
        Tc = truth["Tcart"]

        def one(i):  # frames in parallel threads
            raw = post(C(X[i]))
            im = raw / norm
            lm = local_maxima(im, self.valid)
            for j, w in enumerate(self.win.values()):
                m = lm & w
                v = im[m]
                t = self.tdeg[m]
                o = np.argsort(v)[::-1][:NPK]
                PK[i, j, : len(o), 0], PK[i, j, : len(o), 1] = v[o], t[o]
            az[i] = (np.degrees(np.angle((im[self.w200] * self.E2[self.w200]).sum())) / 2) % 180
            fid[i] = np.corrcoef(raw[self.valid], Tc[i][self.valid].astype(np.float32))[0, 1]
            return im[lm & self.null]

        nullh = list(pool().map(one, range(n)))
        nh = np.sort(np.concatenate(nullh))
        ts = np.linspace(min(nh[0], 0), nh[-1] + 1, 4001)  # grid spans the data
        lam = null_rate(nh, int(self.null.sum()), n, ts)
        the = np.array([threshold_first(lam, ts, int(w.sum()), FA) for w in self.win.values()])
        res = metrics(PK, az, fid, the, truth)
        if keep_frames:
            res["_frames"] = dict(PK=PK, az=az, fid=fid, the=the, norm=norm)
        return res


def metrics(
    PK: np.ndarray, az: np.ndarray, fid: np.ndarray, the: np.ndarray, truth: dict, tol: float = TOL
) -> dict:
    """All scores from the per-frame candidate maxima PK (n, 2, NPK, 2), (200) azimuths, fidelities and the
    empty-ring thresholds ``the`` (one per window)."""
    pres = truth["present"]
    neg, pos = ~pres, pres
    TP = truth["tpeaks"]
    n = len(az)
    res = {}
    for j, k in enumerate(("110", "200")):
        h = np.nan_to_num(PK[:, j, 0, 0].astype(np.float32), nan=-9.0)
        thr = float(np.quantile(h[neg], 1 - FA))
        n_true = n_found = n_det = n_ok = 0
        top_ok = np.zeros(n, bool)
        loc = []
        for i in range(n):
            v, t = PK[i, j, :, 0].astype(np.float32), PK[i, j, :, 1].astype(np.float32)
            d = t[np.nan_to_num(v, nan=-9) > thr]
            tr = TP[i, j][~np.isnan(TP[i, j])]
            n_det += len(d)
            n_true += len(tr)
            if len(d) and len(tr):
                mt = match(d, tr, tol)
                n_ok += len(mt)
                n_found += len(mt)
                loc += mt
                top_ok[i] = wrap(d[0] - tr).min() <= tol
        rec, prec = n_found / max(n_true, 1), n_ok / max(n_det, 1)
        res[k] = dict(
            thr=thr,
            recall_frame=float((h[pos] > thr).mean()),
            correct_frame=float(top_ok[pos].mean()),
            peak_recall=rec,
            peak_precision=prec,
            peak_f1=2 * rec * prec / max(rec + prec, 1e-9),
            loc_err=float(np.median(loc)) if loc else float("nan"),
            auc=auc(h[pos], h[neg]),
            fa_emptyring=float((h[neg] > the[j]).mean()),
            recall_emptyring=float((h[pos] > the[j]).mean()),
        )
    single = pres & np.isnan(truth["alpha"][:, 1])
    azt = truth["az200"]
    e = wrap(az[single] - azt[single])
    strong = single & (truth["amp"][:, 0] > np.median(truth["amp"][single, 0]))
    res["orient"] = dict(
        median=float(np.median(e)),
        p90=float(np.quantile(e, 0.9)),
        median_strong=float(np.median(wrap(az[strong] - azt[strong]))),
    )
    res["fidelity"] = dict(pos=float(np.nanmedian(fid[pos])), neg=float(np.nanmedian(fid[neg])))
    return res


def truth_peaks(sig: np.ndarray, present: np.ndarray, scorer: Scorer, rel: float = 0.3, npk: int = 4):
    """True peaks: maxima of the noiseless crystalline signal (Friedel-averaged Cartesian) in each ring window,
    >= ``rel`` x the window maximum -> (n, 2, npk) azimuths (NaN padded); and the (200) c2 azimuth (n,)."""
    n = len(sig)
    TP = np.full((n, 2, npk), np.nan, np.float32)
    az = np.full(n, np.nan)
    for i in np.flatnonzero(present):
        im = scorer.C(sig[i])
        lm = local_maxima(im, scorer.valid)
        for j, w in enumerate(scorer.win.values()):
            m = lm & w
            v = im[m]
            t = scorer.tdeg[m]
            if not len(v) or v.max() <= 0:
                continue
            keep = v >= rel * v.max()
            o = np.argsort(v[keep])[::-1][:npk]
            TP[i, j, : len(o)] = t[keep][o]
        az[i] = (np.degrees(np.angle((im[scorer.w200] * scorer.E2[scorer.w200]).sum())) / 2) % 180
    return TP, az


def truth_dict(sp, sig: np.ndarray, bg: np.ndarray, dose: float, scorer: Scorer, tp=None) -> dict:
    """Ground truth at ``dose``: flattened noiseless pattern (Cartesian), true peaks and specimen labels."""
    T = flatten(dose * (sig + bg))
    TP, az = tp if tp is not None else truth_peaks(sig, sp.present, scorer)
    return dict(
        present=sp.present,
        alpha=sp.alpha,
        amp=sp.amp,
        tpeaks=TP,
        az200=az,
        Tcart=scorer.truth_cart(T).astype(np.float16),
    )
