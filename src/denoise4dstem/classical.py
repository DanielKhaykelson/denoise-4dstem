"""Classical denoising baselines on polar stacks (n, nr, nth).

PCA   low-rank projection of the flattened frames (mean + k components).
NMF   non-negative low-rank model of the RAW counts (nonnegativity needs counts), reconstruction flattened afterwards.
NLM   non-local means per flattened frame (skimage, fast mode, circular padding in theta), h = factor * sigma_est.
TV    total-variation (Chambolle) per flattened frame, circular padding in theta.
Free parameters (k, factor, weight) are chosen by ``benchmark.choose`` on training rows only.
"""

from __future__ import annotations

from typing import Callable

import numpy as np
from sklearn.decomposition import NMF, PCA
from skimage.restoration import denoise_nl_means, denoise_tv_chambolle, estimate_sigma

from .noise import flatten

PAD = 8  # theta wrap padding (bins) for the per-image filters


def pca_fit(X: np.ndarray, k: int, seed: int = 0) -> Callable[[np.ndarray], np.ndarray]:
    """Fit mean + k principal components on X; returns the projector."""
    n, nr, nth = X.shape
    p = PCA(n_components=k, svd_solver="randomized", random_state=seed).fit(X.reshape(n, -1))
    return (
        lambda Y: p.inverse_transform(p.transform(Y.reshape(len(Y), -1)))
        .reshape(len(Y), nr, nth)
        .astype(np.float32)
    )


def nmf_fit(
    counts: np.ndarray, k: int, seed: int = 0, max_iter: int = 300
) -> Callable[[np.ndarray], np.ndarray]:
    """Fit k non-negative components on raw counts; returns f(counts) -> flattened reconstruction."""
    n, nr, nth = counts.shape
    m = NMF(
        n_components=k,
        init="nndsvda",
        max_iter=max_iter,
        random_state=seed,
        beta_loss="kullback-leibler",
        solver="mu",
    )
    m.fit(np.clip(counts.reshape(n, -1), 0, None))
    return lambda Y: flatten(
        m.inverse_transform(m.transform(np.clip(Y.reshape(len(Y), -1), 0, None)))
        .reshape(len(Y), nr, nth)
        .astype(np.float32)
    )


def _per_image(fn: Callable[[np.ndarray], np.ndarray]) -> Callable[[np.ndarray], np.ndarray]:
    def run(X: np.ndarray) -> np.ndarray:
        out = np.empty_like(X)
        for i, x in enumerate(X):
            xp = np.concatenate([x[:, -PAD:], x, x[:, :PAD]], 1)
            out[i] = fn(xp)[:, PAD:-PAD]
        return out

    return run


def nlm(factor: float) -> Callable[[np.ndarray], np.ndarray]:
    """Non-local means, patch 5, search 6, h = factor * estimated noise sigma of each frame."""

    def f(x):
        s = float(estimate_sigma(x))
        return denoise_nl_means(
            x, h=factor * s, sigma=s, patch_size=5, patch_distance=6, fast_mode=True
        ).astype(np.float32)

    return _per_image(f)


def tv(weight: float) -> Callable[[np.ndarray], np.ndarray]:
    """Total-variation denoising (Chambolle) with the given weight (flattened data have unit SD)."""
    return _per_image(lambda x: denoise_tv_chambolle(x, weight=weight).astype(np.float32))
