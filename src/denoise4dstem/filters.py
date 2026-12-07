"""Post-filters applied to Cartesian frames (sigma in px)."""

from __future__ import annotations

from typing import Callable

import numpy as np
from scipy.ndimage import gaussian_filter

Filter = Callable[[np.ndarray], np.ndarray]


def gaussian(sigma: float) -> Filter:
    """Plain Gaussian blur G_sigma (identity for sigma 0)."""
    return (lambda x: gaussian_filter(x, sigma)) if sigma else (lambda x: x)


def masked_gaussian(mask: np.ndarray, sigma: float) -> Filter:
    """Mask-aware blur G(img M) / G(M) inside the mask, 0 outside (identity for sigma 0).

    Pixels near the mask edge are not darkened by the zeros beyond it."""
    if not sigma:
        return lambda x: x
    M = mask.astype(np.float32)
    gm = np.maximum(gaussian_filter(M, sigma), 1e-3)
    return lambda x: np.where(M > 0, gaussian_filter(x * M, sigma) / gm, 0)
