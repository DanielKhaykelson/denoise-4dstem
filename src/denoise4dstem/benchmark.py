"""Shared machinery for comparing denoisers on every scan of the dose series.

Every learned or tuned method is applied 2-fold by scan-row parity (a frame is only denoised by a model that did not
see its row).  Every free parameter of a classical method is chosen self-supervised, by the half-consistency loss
mean ||f(A) - B||^2 over training rows (the Noise2Noise criterion: B's noise is independent of A, so this ranks f by
its distance to the signal).  Scoring: detection at 1% false alarms (empty-ring rule, threshold grid spanning the data) and per-half (200) orientation
error (as 22/24), with a shuffled-position control: a method that imposes the population mean makes even unrelated
frames agree, so its orient_shuffled is far below the ~39 deg of independent frames.
"""

from __future__ import annotations

from typing import Callable, Dict, Sequence, Tuple

import numpy as np

from .config import dataset
from .detect import detect, null_rate, ring_windows, threshold_first
from .filters import masked_gaussian
from .geometry import Cart
from .orientation import axis_deg

FP = 0.01
NULL = (74, 86)
OFF = {"scan05": 0, "scan06": -1}  # column offset of scans 05/06 (49 frames/row) to scan01 coordinates
H, W0 = 50, 48
Triple = Tuple[np.ndarray, np.ndarray, np.ndarray]  # (full frame, half A, half B), flattened polar stacks


def scan01_index(name: str, W: int) -> np.ndarray:
    """For every scan01 position (H*48), the frame index in scan `name` (-1 if off its raster)."""
    rr, cc = np.divmod(np.arange(H * W0), W0)
    cc = cc + OFF.get(name, 0)
    return np.where((cc >= 0) & (cc < W), rr * W + cc, -1)


def rows_parity(n: int, W: int) -> np.ndarray:
    """Fold label of every frame: the parity of its scan row (the 2-fold split used everywhere)."""
    return (np.arange(n) // W) % 2


def kfold(
    n: int,
    W: int,
    fit: Callable[[np.ndarray, int], Callable[[np.ndarray], np.ndarray]],
    apply: Dict[str, np.ndarray],
) -> Dict[str, np.ndarray]:
    """fit(train_idx, fold) -> f; f is applied to the rows of the other parity of every stack in ``apply``."""
    par = rows_parity(n, W)
    out = {k: np.zeros((len(v),) + v.shape[-2:], np.float32) for k, v in apply.items()}
    for f in range(2):
        model = fit(np.flatnonzero(par != f), f)
        te = np.flatnonzero(par == f)
        for k, v in apply.items():
            out[k][te] = model(v[te])
    return out


def half_consistency(f: Callable[[np.ndarray], np.ndarray], A: np.ndarray, B: np.ndarray) -> float:
    """mean ||f(A) - B||^2: the self-supervised selection loss (A, B flattened halves of the same frames)."""
    return float(((f(A) - B) ** 2).mean())


def choose(
    params: Sequence,
    make: Callable[[object], Callable[[np.ndarray], np.ndarray]],
    A: np.ndarray,
    B: np.ndarray,
):
    """Parameter with the lowest half-consistency loss; returns (best, {param: loss})."""
    loss = {p: half_consistency(make(p), A, B) for p in params}
    return min(loss, key=loss.get), loss


def evaluate(
    name: str,
    M: Dict[str, Triple],
    sigmas: Dict[str, Sequence[float]],
    default: Sequence[float] = (0, 1),
    log: Callable[[str], None] = print,
) -> Dict[str, dict]:
    """Score every method (and post-blur sigma) on scan ``name``."""
    ds = dataset(name)
    nr, nth = next(iter(M.values()))[0].shape[1:]
    rmin = float(ds.rmin)
    rmax = int(min(rmin + nr - 2, 94))
    C = Cart(rmin, nr, nth, rmax)
    R = C.r
    valid = ~C.out & (R >= rmin + 3) & (R <= min(rmax, rmin + nr - 2) - 2)
    win = ring_windows(R, {"110": ds.r110, "200": ds.r200}, valid=valid)
    nullm = (R >= NULL[0]) & (R <= NULL[1]) & valid
    E = np.exp(-2j * C.theta)[win["200"]]
    res = {}
    from .simeval import recentre

    for meth, (X, XA, XB) in M.items():
        X, XA, XB = recentre(X), recentre(XA), recentre(XB)  # same zero level for every method
        for s in sigmas.get(meth, default):
            post = masked_gaussian(~C.out, s)
            amp = np.zeros(len(X))
            phA = np.zeros(len(X))
            phB = np.zeros(len(X))

            def grab(i, im, norm):
                amp[i] = abs((im[win["200"]] * E).sum())
                phA[i] = axis_deg((post(C(XA[i]))[win["200"]] * E).sum())
                phB[i] = axis_deg((post(C(XB[i]))[win["200"]] * E).sum())

            nullh = []
            d = detect(
                X,
                XA,
                XB,
                post,
                C,
                R,
                C.out,
                win,
                nullm,
                valid=valid,
                ts=np.zeros(1),
                on_image=grab,
                null_out=nullh,
            )
            nh = np.sort(np.concatenate(nullh))
            ts = np.linspace(min(nh[0], 0), nh[-1] + 1, 4001)  # grid spans the data
            lam = null_rate(nh, int(nullm.sum()), len(X), ts)
            th = {
                k: threshold_first(lam, ts, d.area[k] / 2, FP) for k in win
            }  # /2: Friedel-averaged, every maximum counted twice
            wr = lambda a: np.minimum(np.abs(a) % 180, 180 - np.abs(a) % 180)
            dp = wr(phA - phB)
            strong = amp > np.median(amp)
            dsh = wr(phA - phB[np.random.default_rng(1).permutation(len(phB))])
            key = "%s|%g" % (meth, s)
            res[key] = dict(
                det110=float((d.heights["110"] > th["110"]).mean()),
                det200=float((d.heights["200"] > th["200"]).mean()),
                orient=float(1.4826 * np.median(dp) / np.sqrt(2)),
                orient_strong=float(1.4826 * np.median(dp[strong]) / np.sqrt(2)),
                orient_shuffled=float(1.4826 * np.median(dsh) / np.sqrt(2)),
                thr110=th["110"],
                thr200=th["200"],
            )
            log("%s %s %s" % (name, key, {k: round(v, 3) for k, v in res[key].items()}))
    return res
