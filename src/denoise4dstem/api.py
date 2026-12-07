"""One call for every denoiser of the paper.

    from denoise4dstem.api import denoise
    out = denoise(frames, method="auto", rmin=36, rmax=103)           # frames: (ny, nx, H, W) integer counts
    out["method"], out["half_correlation"]   what "auto" chose, and the measurement it chose by
    out["polar"]      (ny*nx, nr, 180)  denoised, flattened polar patterns
    out["cartesian"]  (ny*nx, 2 rmax, 2 rmax)  the same, Friedel-averaged, on the detector grid
    out["half_a"], out["half_b"]   the method applied to the two binomial halves (for noise maps and checks)

Everything is done per frame from the frame's own counts: binomial split of the integer counts, counts-preserving
polar unroll of both halves, flattening, training 2-fold by scan row (no frame is denoised by a network that saw it).
Uses the GPU if torch sees one.

method="auto" measures the correlation between the two binomial halves first.  If they are independent (a true counting
detector, or clustered events) it runs N2N on the count split; if they share electrons (charge sharing) it runs the
structured blind-spot network ("blind_patch") with a hidden patch as large as the measured reach of the correlation.
"""

from typing import Optional, Tuple

import numpy as np

from .blindpatch import half_correlation, patch_size
from .geometry import AreaPolar, Cart
from .methods import ALL, run_all

NAMES = {
    "gaussian": "Flattened",
    "conventional": "Flattened",
    "n2n": "N2N binomial",
    "n2n_big": "N2N binomial, big",
    "blind_patch": "Blind patch",
    "n2n_neighbours": "N2N neighbours",
    "n2n_scan": "N2N scan-to-scan",
    "n2v": "Noise2Void",
    "n2s": "Noise2Self",
    "n2score": "Noise2Score",
    "pca": "PCA",
    "nmf": "NMF",
    "nlm": "NLM",
    "tv": "TV",
}


def centre_of(frames: np.ndarray, n: int = 500, seed: int = 0) -> Tuple[float, float]:
    """Centre (cy, cx) of the direct beam: centroid of the brightest 0.05 % of pixels of the mean of n frames."""
    f = frames.reshape((-1,) + frames.shape[-2:])
    i = np.sort(np.random.default_rng(seed).choice(len(f), min(n, len(f)), replace=False))
    m = np.mean([f[k] for k in i], 0)
    w = np.where(m >= np.quantile(m, 0.9995), m, 0.0)
    yy, xx = np.mgrid[: m.shape[0], : m.shape[1]]
    return float((w * yy).sum() / w.sum()), float((w * xx).sum() / w.sum())


def denoise(
    frames: np.ndarray,
    method: str = "auto",
    rmin: int = 36,
    rmax: int = 103,
    centre: Optional[Tuple[float, float]] = None,
    second_scan: Optional[np.ndarray] = None,
    sigma: float = 0.0,
    seed: int = 0,
    log=print,
) -> dict:
    """frames: (ny, nx, H, W) integer counts, one scan.  method: one of NAMES (or a name from methods.ALL).
    rmin, rmax: radial range (px) that contains the reflections and an empty ring beyond them.
    second_scan: the same positions scanned again; only for method="n2n_scan".
    sigma: optional Gaussian post-filter (px) on the Cartesian output; "gaussian" with sigma=3 is the conventional
    analysis."""
    assert frames.ndim == 4, "frames must be (ny, nx, H, W)"
    assert np.issubdtype(frames.dtype, np.integer), "integer counts are needed for the binomial split"
    ny, nx, H, W = frames.shape
    n = ny * nx
    nr, nth = rmax - rmin + 1, 180
    cy, cx = centre or centre_of(frames)
    U = AreaPolar((H, W), cy, cx, rmin, nr, nth)
    rng = np.random.default_rng(seed)
    A = np.zeros((n, nr, nth), np.float32)
    B = np.zeros_like(A)
    f = frames.reshape(n, H, W)
    for i in range(n):
        a = rng.binomial(f[i], 0.5)
        A[i] = U(a)
        B[i] = U(f[i] - a)
    Chalf = half_correlation(A, B)
    pch = patch_size(Chalf)
    if method == "auto":
        method = "blind_patch" if pch else "n2n"
        log(
            "halves %s: using %s"
            % (
                (
                    "share electrons (patch %dx%d)" % (2 * pch[0] + 1, 2 * pch[1] + 1)
                    if pch
                    else "are independent"
                ),
                method,
            )
        )
    name = NAMES.get(method, method)
    assert name in ALL, "unknown method %r; choose from %s" % (method, sorted(NAMES))
    X2 = None
    if name == "N2N scan-to-scan":
        assert (
            second_scan is not None and second_scan.shape == frames.shape
        ), "n2n_scan needs second_scan of the same shape"
        g = second_scan.reshape(n, H, W)
        X2 = np.stack([U(g[i]) for i in range(n)])
    M, P = run_all(A, B, nx, X2=X2, only=[name], log=log, seed=seed)
    X, XA, XB = M[name]
    C = Cart(rmin, nr, nth, rmax)
    cart = np.stack([C(x) for x in X])
    if sigma > 0:
        from scipy.ndimage import gaussian_filter

        cart = np.stack([gaussian_filter(c, sigma) for c in cart])
    return dict(
        polar=X,
        half_a=XA,
        half_b=XB,
        cartesian=cart,
        centre=(cy, cx),
        rmin=rmin,
        parameters=P,
        method=method,
        half_correlation=Chalf,
        patch=pch,
    )
