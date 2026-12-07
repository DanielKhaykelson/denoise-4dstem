"""Noise2Score (Kim & Ye 2021) for Poisson counts: learn the score of the NOISY data from single images, then denoise
with Tweedie's formula.  No pairs, no blind spot.

Score: amortised residual denoising autoencoder (AR-DAE).  For a batch y, perturbation scale a ~ U(A_MIN, A_MAX) and
u ~ N(0, 1):  loss = || u + a g(y + a u) ||^2  ->  g ~ d/dy log p(y)  as a -> 0.
Poisson Tweedie (scale 1, integer counts):  x_hat = (y + 1/2) exp(g(y + 1/2)).
Caveat: polar resampling makes the counts non-integer and spatially correlated (Fano ~0.6 after interpolation), so
the Poisson assumption is approximate; this is reported as an ablation.
"""

from __future__ import annotations

import numpy as np
import torch

from .n2n import DEV, Model, fit, predict
from .noise import flatten

A_MIN, A_MAX = 0.05, 0.2
SCALE = 0.2  # counts are multiplied by this before the network (typical values ~1)


def train_score(counts: np.ndarray, seed: int = 0, epochs: int = 30) -> Model:
    """Fit g on raw counts (n, nr, nth); the network sees SCALE * counts."""

    def step(model: Model, x: torch.Tensor, _y) -> torch.Tensor:
        a = torch.empty(x.shape[0], 1, 1, 1, device=x.device).uniform_(A_MIN, A_MAX)
        u = torch.randn_like(x)
        return (u + a * model(x + a * u)).pow(2).mean()

    return fit(
        (SCALE * counts).astype(np.float32),
        None,
        step,
        Model(None, "mse", fold=False),
        seed=seed,
        epochs=epochs,
    )


def denoise(model: Model, counts: np.ndarray) -> np.ndarray:
    """Tweedie estimate of the rate, flattened.  The score is learned in scaled units: s_counts = SCALE * s_scaled."""
    y = counts.astype(np.float32) + 0.5
    s = SCALE * predict(model, SCALE * y)
    return flatten(y * np.exp(np.clip(s, -5, 5)))
