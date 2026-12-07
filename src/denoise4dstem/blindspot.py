"""Blind-spot baselines on the same network and loop: Noise2Void (neighbour swap) and Noise2Self
(J-invariant grid mask).  Tuned settings (step147, quadratic-in-log fit on a tuning split):
N2V mask fraction 0.20, N2S grid stride 2."""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
import torch

from .n2n import Model, fit

N2V_FRAC = 0.20
N2S_STRIDE = 2


def neighbour_swap(x: torch.Tensor, frac: float = 0.02) -> Tuple[torch.Tensor, torch.Tensor]:
    """N2V masking: a random ``frac`` of pixels takes the value of a random 5x5 neighbour (not itself)."""
    b, c, h, w = x.shape
    m = torch.rand(b, 1, h, w, device=x.device) < frac
    offs = [(dy, dx) for dy in (-2, -1, 1, 2) for dx in (-2, -1, 0, 1, 2)]
    cand = torch.stack([torch.roll(x, (dy, dx), dims=(-2, -1)) for dy, dx in offs])
    pick = torch.randint(0, len(offs), (b, 1, h, w), device=x.device)
    donor = cand.gather(0, pick.unsqueeze(0).expand(1, -1, c, -1, -1))[0] if c == 1 else cand[0]
    return torch.where(m, donor, x), m


def grid_mask(x: torch.Tensor, stride: int = 4) -> Tuple[torch.Tensor, torch.Tensor]:
    """N2S masking: one random grid offset held out, replaced by the mean of its 4 neighbours."""
    b, c, h, w = x.shape
    oy = int(torch.randint(0, stride, (1,)))
    ox = int(torch.randint(0, stride, (1,)))
    m = torch.zeros(1, 1, h, w, dtype=torch.bool, device=x.device)
    m[..., oy::stride, ox::stride] = True
    m = m.expand(b, 1, h, w)
    nb = 0.25 * (torch.roll(x, 1, -1) + torch.roll(x, -1, -1) + torch.roll(x, 1, -2) + torch.roll(x, -1, -2))
    return torch.where(m, nb, x), m


def train_blindspot(
    kind: str, X: np.ndarray, param: Optional[float] = None, seed: int = 0, epochs: int = 30
) -> Model:
    """Train N2V (``kind='n2v'``, param = mask fraction) or N2S (``'n2s'``, param = stride) on flattened X;
    the loss is the MSE on the masked pixels only, output even-projected."""
    if kind == "n2v":
        mask = lambda x: neighbour_swap(x, frac=float(N2V_FRAC if param is None else param))
    elif kind == "n2s":
        mask = lambda x: grid_mask(x, stride=int(N2S_STRIDE if param is None else param))
    else:
        raise ValueError(kind)

    def step(model: Model, x: torch.Tensor, _y: None) -> torch.Tensor:
        xin, m = mask(x)
        return ((model(xin) - x).pow(2) * m).sum() / m.sum().clamp_min(1)

    return fit(X, None, step, Model(None, "mse", True), seed=seed, epochs=epochs)
