"""Every denoiser of the comparison, from the raw polar binomial halves of one scan.

All learned / tuned methods run 2-fold by scan-row parity (``benchmark.kfold``): a frame is only ever denoised by a
model that did not see its row.  Free parameters of the classical methods are chosen self-supervised on training
rows by the half-consistency loss ||f(A) - B||^2 (``benchmark.choose``).  Every method returns the triple
(f(full frame), f(half A), f(half B)) as flattened polar stacks; the halves are needed by the detector's noise map.

  Flattened              azimuthal-median subtraction only (the conventional pipeline; add a Gaussian post-filter)
  N2N binomial           19k-parameter CNN, flattened half A -> half B (MSE)
  N2N binomial, big      222k-parameter dilated CNN (receptive field 45 px), same training
  N2N binomial, Poisson  raw half counts A -> B, Poisson NLL; applied to (A+B)/2 and each half, flattened after
  N2N scan-to-scan       flattened full frame of exposure 1 -> exposure 2 of the same position (needs X2)
  N2N scan-to-scan, big  the same with the 222k-parameter network
  N2N neighbours         the big network fed the 3x3 neighbourhood of probe positions (half A of all nine) -> half B
                         of the centre: N2N with the spatial pooling of 4D-SSD (Kamijo et al. 2026)
All N2N networks train on both directions of every pair (A -> B and B -> A).
  Noise2Void / Noise2Self  blind-spot training on the flattened full frame (single exposure, no pairs)
  Noise2Score            learned score of the noisy counts + Poisson Tweedie (single exposure)
  PCA / NMF              low-rank models of the whole scan (k chosen on held-out training rows)
  NLM / TV               per-frame non-local means / total variation (strength chosen as above)
"""

from __future__ import annotations

import time
from typing import Callable, Dict, Optional, Sequence

import numpy as np

from . import classical, noise2score
from .benchmark import choose, kfold
from .blindpatch import half_correlation, patch_size, train_patch
from .blindspot import train_blindspot
from .n2n import BigNet, predict, train
from .noise import flatten

GRID = dict(
    PCA=(2, 4, 8, 16, 32, 64),
    NMF=(4, 8, 16, 32),
    NLM=(0.4, 0.6, 0.8, 1.0, 1.3, 1.8, 2.5, 3.5, 5.0),
    TV=(0.1, 0.2, 0.4, 0.8, 1.6, 3.2, 6.4, 12.8),
)
NSEL = 300
ALL = (
    "Flattened",
    "N2N binomial",
    "N2N binomial, big",
    "N2N binomial, Poisson",
    "N2N scan-to-scan",
    "N2N scan-to-scan, big",
    "N2N neighbours",
    "Noise2Void",
    "Noise2Self",
    "Noise2Score",
    "PCA",
    "NMF",
    "NLM",
    "TV",
    "Blind patch",
)
# "Blind patch": structured blind-spot network (blindpatch.py).  The paper's outputs were made by scripts 58 / 59 with the
# 7 x 3 patch measured on scan 1; run_all measures the patch on the data it is given.


def _reflatten(v: np.ndarray) -> np.ndarray:
    """Subtract the azimuthal median at every radius (as flattening does)."""
    return (v - np.median(v, -1, keepdims=True)).astype(np.float32)


def _apply(model, post: Optional[Callable] = None) -> Callable[[np.ndarray], np.ndarray]:
    """Turn a trained network into a function of the frames to denoise (optionally post-processed)."""

    def denoise(v):
        out = predict(model, v)
        return post(out) if post else out

    return denoise


def _big9():
    """The big network with the nine positions of a 3 x 3 neighbourhood as input channels."""
    return BigNet(cin=9)


def neigh(X: np.ndarray, W: int) -> np.ndarray:
    """(n, nr, nth) raster stack -> (n, 9, nr, nth): the 3x3 neighbourhood of every position (edges replicated);
    channel 4 is the position itself."""
    n = len(X)
    H = n // W
    assert H * W == n, "neighbours need a full raster"
    r, c = np.divmod(np.arange(n), W)
    return np.stack(
        [
            X[np.clip(r + dy, 0, H - 1) * W + np.clip(c + dx, 0, W - 1)]
            for dy in (-1, 0, 1)
            for dx in (-1, 0, 1)
        ],
        1,
    )


def run_all(
    A: np.ndarray,
    B: np.ndarray,
    W: int,
    X2: Optional[np.ndarray] = None,
    X2_ok: Optional[np.ndarray] = None,
    only: Optional[Sequence[str]] = None,
    log: Callable[[str], None] = print,
    seed: int = 0,
):
    """-> (methods {name: (X, XA, XB)}, chosen parameters {name|fold: ...}).
    X2: the second exposure of every frame (raw counts, same order); X2_ok marks frames that have one."""
    only = set(only or ALL)
    n = len(A)
    F, nA, nB = flatten(A + B), flatten(A), flatten(B)
    trip = {"X": F, "A": nA, "B": nB}
    M, P, t0, rng = {}, {}, time.time(), np.random.default_rng(seed)

    def say(name):
        log("  %-24s %.1f min" % (name, (time.time() - t0) / 60))

    def put(name, o):
        """Store a method's output, re-flattened.  Reflections are anisotropic; a network trained on half-dose frames
        and applied to the full frame can add an isotropic offset several times larger than the signal (1/4 dose),
        which would otherwise dominate peak finding and the fidelity score."""
        M[name] = (_reflatten(o["X"]), _reflatten(o["A"]), _reflatten(o["B"]))
        say(name)

    def split(tr):
        p = rng.permutation(tr)
        return p[: len(p) // 2], p[len(p) // 2 :]

    if "Flattened" in only:
        M["Flattened"] = (F, nA, nB)

    if "N2N binomial" in only:

        def fit(tr, f):
            return _apply(train(nA[tr], nB[tr], seed=f, sym=True))

        put("N2N binomial", kfold(n, W, fit, trip))

    if "Blind patch" in only:
        hw = patch_size(half_correlation(A, B)) or (0, 0)  # (0, 0): independent halves, a plain blind spot
        P["Blind patch|patch"] = "%dx%d" % (2 * hw[0] + 1, 2 * hw[1] + 1)

        def fit(tr, f):
            return train_patch(F[tr], hw[0], hw[1], seed=f)

        put("Blind patch", kfold(n, W, fit, trip))

    if "N2N binomial, big" in only:

        def fit(tr, f):
            return _apply(train(nA[tr], nB[tr], seed=f, net_fn=BigNet, sym=True))

        put("N2N binomial, big", kfold(n, W, fit, trip))

    if "N2N binomial, Poisson" in only:

        def fit(tr, f):
            return _apply(train(A[tr], B[tr], loss="poisson", seed=f, sym=True), post=flatten)

        put("N2N binomial, Poisson", kfold(n, W, fit, {"X": (A + B) / 2, "A": A, "B": B}))

    if "N2N scan-to-scan" in only and X2 is not None:
        T = flatten(X2)
        ok = np.ones(n, bool) if X2_ok is None else X2_ok

        def fit(tr, f):
            use = tr[ok[tr]]  # training frames that have a second exposure
            return _apply(train(F[use], T[use], seed=f, sym=True))

        put("N2N scan-to-scan", kfold(n, W, fit, trip))
        del T

    if "N2N scan-to-scan, big" in only and X2 is not None:  # the network of the blind patch and of "N2N binomial, big"
        T = flatten(X2)
        ok = np.ones(n, bool) if X2_ok is None else X2_ok

        def fit(tr, f):
            use = tr[ok[tr]]
            return _apply(train(F[use], T[use], seed=f, net_fn=BigNet, sym=True))

        put("N2N scan-to-scan, big", kfold(n, W, fit, trip))
        del T

    if "N2N neighbours" in only:
        NA, NB = neigh(nA, W), neigh(nB, W)

        def fit(tr, f):
            # both directions: neighbourhood of A -> centre of B, and back
            inputs = np.concatenate([NA[tr], NB[tr]])
            targets = np.concatenate([nB[tr], nA[tr]])
            return _apply(train(inputs, targets, seed=f, net_fn=_big9))

        put("N2N neighbours", kfold(n, W, fit, {"X": neigh(F, W), "A": NA, "B": NB}))
        del NA, NB

    for kind, nm in (("n2v", "Noise2Void"), ("n2s", "Noise2Self")):
        if nm in only:

            def fit(tr, f, kind=kind):
                return _apply(train_blindspot(kind, F[tr], seed=f))

            put(nm, kfold(n, W, fit, trip))

    if "Noise2Score" in only:

        def fit(tr, f):
            full = noise2score.train_score(A[tr] + B[tr], seed=f)
            half = noise2score.train_score(np.concatenate([A[tr], B[tr]]), seed=f)
            thr = 1.5 * A.mean()
            return lambda v: noise2score.denoise(full if v.mean() > thr else half, v)

        put("Noise2Score", kfold(n, W, fit, {"X": A + B, "A": A, "B": B}))
    if "PCA" in only:

        def fit(tr, f):
            a, b = split(tr)
            k, loss = choose(GRID["PCA"], lambda k: classical.pca_fit(nA[a], k), nA[b], nB[b])
            P["PCA|fold%d" % f] = k
            return classical.pca_fit(F[tr], k)

        put("PCA", kfold(n, W, fit, trip))
    if "NMF" in only:

        def fit(tr, f):
            a, b = split(tr)
            a, b = a[:600], b[:300]
            k, loss = choose(GRID["NMF"], lambda k: classical.nmf_fit(A[a], k), A[b], flatten(B[b]))
            P["NMF|fold%d" % f] = k
            return classical.nmf_fit((A + B)[tr], k)

        put("NMF", kfold(n, W, fit, {"X": A + B, "A": A, "B": B}))
    for nm, make in (("NLM", classical.nlm), ("TV", classical.tv)):
        if nm in only:

            def fit(tr, f, nm=nm, make=make):
                s = rng.choice(tr, min(NSEL, len(tr)), replace=False)
                p, loss = choose(GRID[nm], make, nA[s], nB[s])
                P["%s|fold%d" % (nm, f)] = p
                return make(p)

            put(nm, kfold(n, W, fit, trip))
    return M, P
