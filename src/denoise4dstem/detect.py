"""Peak detection on Cartesian frames with a MEASURED false-positive rate.

Each frame -> Cartesian (Friedel-averaged) -> post-filter -> divided by its noise SD per 1-px ring
(from half differences of the same method).  Peaks are 5x5 local maxima.  The empty ring (no
reflections) gives lambda(t), the rate of local maxima above t per px^2; the false-positive rate
for a window of area A is FP(t) = 1 - exp(-lambda(t) A).  Heights / thresholds are in noise units.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional

import numpy as np
from scipy.ndimage import label, maximum_filter, maximum_position

from .filters import Filter
from .geometry import Cart
from .noise import noise_norm

TS_ROC = np.linspace(0, 12, 241)  # step181 ROC grid (noise units)
TS_FINE = np.linspace(0, 12, 481)  # step182 / paper fields
TS_WIDE = np.linspace(-2, 14, 1601)  # step189/190


WINDOW = {"110": (-3.0, 3.0), "200": (-5.0, 4.0)}
# Search window around each ring radius (px).  (200): 59-68 px for r200 = 64.  Real arcs are radially broader than
# +-3 px and many sit on the inner side of the ring; the wider window detects more at the same 1 % false alarms
# (scan 1: 76 -> 80 %, simulation 66 -> 67 %; scripts/48_window_test.py) and stays clear of the (110) arcs, which end
# near 52 px.


def ring_windows(
    R: np.ndarray, radii: Dict[str, float], half: Optional[float] = None, valid: Optional[np.ndarray] = None
) -> Dict[str, np.ndarray]:
    """{name: r + lo <= R <= r + hi (& valid)} windows around each ring radius (px); lo, hi from WINDOW (or +-half)."""
    lim = lambda k: (-half, half) if half is not None else WINDOW.get(k, (-3.0, 3.0))
    return {
        k: (R >= r + lim(k)[0]) & (R <= r + lim(k)[1]) & (True if valid is None else valid)
        for k, r in radii.items()
    }


def local_maxima(im: np.ndarray, valid: np.ndarray, size: int = 5) -> np.ndarray:
    """Pixels equal to the maximum of their size x size neighbourhood, inside ``valid``."""
    return (im == maximum_filter(im, size)) & valid


def null_rate(null_heights: np.ndarray, null_px: int, n_frames: int, ts: np.ndarray) -> np.ndarray:
    """lambda(t): maxima above t per px^2 of empty ring (null_heights sorted)."""
    return (len(null_heights) - np.searchsorted(null_heights, ts)) / (null_px * n_frames)


def false_positive(lam: np.ndarray, area: float) -> np.ndarray:
    """FP(t) = 1 - exp(-lambda(t) area): chance a pure-noise maximum above t lands in the window."""
    return 1 - np.exp(-lam * area)


def threshold_interp(lam: np.ndarray, ts: np.ndarray, area: float, fp: float) -> float:
    """Threshold (noise units) at false-positive rate fp, interpolated on the (decreasing) FP curve."""
    f = false_positive(lam, area)
    return float(np.interp(fp, f[::-1], ts[::-1]))


def threshold_first(lam: np.ndarray, ts: np.ndarray, area: float, fp: float) -> float:
    """Smallest grid threshold whose FP rate is <= fp (step189/190 rule)."""
    return float(ts[np.argmax(false_positive(lam, area) <= fp)])


@dataclass
class Detection:
    """Per-frame window maxima (noise units), the empty-ring rate and the noise map."""

    heights: Dict[str, np.ndarray]
    lam: np.ndarray
    ts: np.ndarray
    area: Dict[str, int]
    norm: np.ndarray

    def threshold(self, k: str, fp: float, rule: str = "interp") -> float:
        """Detection threshold for window k at false-alarm rate fp, from the measured empty-ring rate."""
        f = threshold_interp if rule == "interp" else threshold_first
        return f(self.lam, self.ts, self.area[k], fp)

    def roc(self, k: str):
        """(FP(t), TP(t)) over the threshold grid; TP = fraction of frames with a window maximum > t."""
        return false_positive(self.lam, self.area[k]), np.array(
            [(self.heights[k] > t).mean() for t in self.ts]
        )

    def tp_at(self, k: str, fp: float) -> float:
        """Detected fraction at false-positive rate fp, interpolated on the ROC curve (step181)."""
        f, tp = self.roc(k)
        return float(np.interp(fp, f[::-1], tp[::-1]))


_POOL = None


def pool():
    """Shared thread pool for per-frame work (results are identical to the serial loop)."""
    global _POOL
    if _POOL is None:
        import os
        from concurrent.futures import ThreadPoolExecutor

        _POOL = ThreadPoolExecutor(max_workers=min(16, os.cpu_count() or 4))
    return _POOL


def detect(
    X: np.ndarray,
    XA: np.ndarray,
    XB: np.ndarray,
    post: Filter,
    cart: Optional[Cart],
    R: np.ndarray,
    out: np.ndarray,
    windows: Dict[str, np.ndarray],
    null: np.ndarray,
    valid: Optional[np.ndarray] = None,
    ts: np.ndarray = TS_FINE,
    nsub: int = 600,
    seed: int = 0,
    on_image: Optional[Callable[[int, np.ndarray, np.ndarray], None]] = None,
    null_out: Optional[list] = None,
) -> Detection:
    """Run the detector over frames X (polar if ``cart`` is given, else already Cartesian).

    XA, XB: the two halves (same method) used for the noise map (``nsub`` frames, seed ``seed``).
    windows / null: boolean masks (px); valid: where maxima count (default ~out).
    ``on_image(i, im, norm)`` is called with every normalised frame (for extra per-frame metrics).
    ``null_out`` (a list) receives the empty-ring maxima of every frame, for thresholds on a custom grid.
    """
    C = cart if cart is not None else (lambda x: x)
    valid = ~out if valid is None else valid
    ring = np.round(R).astype(int)
    sub = np.random.default_rng(seed).choice(len(XA), min(nsub, len(XA)), replace=False)
    norm = noise_norm(np.stack(list(pool().map(lambda i: post(C(XA[i])) - post(C(XB[i])), sub))), ring, out)
    heights = {k: np.full(len(X), -9.0) for k in windows}

    def one(i):  # frames in parallel threads (scipy.ndimage releases the GIL)
        im = post(C(X[i])) / norm
        lm = local_maxima(im, valid)
        for k, w in windows.items():
            heights[k][i] = im[lm & w].max(initial=-9)
        if on_image is not None:
            on_image(i, im, norm)
        return im[lm & null]

    nullh = list(pool().map(one, range(len(X))))
    if null_out is not None:
        null_out.extend(nullh)
    lam = null_rate(np.sort(np.concatenate(nullh)), int(null.sum()), len(X), ts)
    return Detection(heights, lam, ts, {k: int(w.sum()) for k, w in windows.items()}, norm)


def blob_radii(im: np.ndarray, thr: float, valid: np.ndarray, R: np.ndarray) -> np.ndarray:
    """Radius (px) of the maximum of every connected region above thr inside valid."""
    lab, n = label((im > thr) & valid)
    return np.array([R[p] for p in maximum_position(im, lab, range(1, n + 1))]) if n else np.zeros(0)
