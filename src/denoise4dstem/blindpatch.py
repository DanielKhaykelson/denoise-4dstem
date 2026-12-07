"""Structured blind-spot network ("blind patch") for counting detectors that share charge.

One electron gives counts in several adjacent pixels, so the noise of a pixel can be predicted from its neighbours and
the two halves of a binomial count split share electrons: Noise2Noise on the split and a plain blind spot both learn to
keep the noise.  Here the network sees the whole frame except a patch around the pixel it predicts; the patch is as
large as the measured reach of the correlation between the two halves.

    C = half_correlation(A, B)            # (2 lag + 1, 2 lag + 1) map over (radial, azimuthal) offsets
    patch = patch_size(C)                 # (hr, ht) half-sizes, or None if the halves are independent
    apply = train_patch(X, *patch)        # X: flattened polar frames (n, nr, nth); one frame, no split
    Y = apply(X)                          # every pixel predicted with its own patch hidden

A, B: the raw polar binomial halves of the frames, in scan order (consecutive frames are used as the control).
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np
import torch

from .n2n import DEV, BigNet, Model

STRIDE = 8  # grid of target pixels; patches up to 7 x 7 bins fit between targets


def half_correlation(A: np.ndarray, B: np.ndarray, lag: int = 5, rows: Optional[slice] = None) -> np.ndarray:
    """Correlation between half A at p and half B at p + (dr, dtheta), for |dr|, |dtheta| <= lag.

    Both halves are centred on their scan mean.  The same product with half B of the NEXT frame (same specimen, no
    shared electron) is subtracted, which removes what the signal contributes.  Normalised by the variance of a half.
    Independent counts give zero everywhere; charge sharing gives a peak whose extent is the patch to hide.
    ``rows``: radial bins to use (default all)."""
    rows = rows or slice(None)
    a = A - A.mean(0)
    b = B - B.mean(0)
    var = float((a[:, rows] ** 2).mean())
    C = np.zeros((2 * lag + 1, 2 * lag + 1))
    for i, dr in enumerate(range(-lag, lag + 1)):
        for j, dt in enumerate(range(-lag, lag + 1)):
            s = np.roll(np.roll(b, -dr, 1), -dt, 2)[:, rows]
            C[i, j] = float((a[:-1, rows] * s[:-1]).mean() - (a[:-1, rows] * s[1:]).mean()) / var
    return C


def patch_size(C: np.ndarray, thr: float = 0.03, cap: int = 3) -> Optional[Tuple[int, int]]:
    """Half-sizes (hr, ht) of the smallest patch that covers every offset with correlation above ``thr``; None if no
    offset is above it (independent halves: use Noise2Noise on the count split).  Capped at ``cap`` (7 bins).
    """
    lag = C.shape[0] // 2
    dr, dt = np.nonzero(C > thr)
    if len(dr) == 0:
        return None
    return min(int(np.abs(dr - lag).max()), cap), min(int(np.abs(dt - lag).max()), cap)


def hide(x: torch.Tensor, oy: int, ox: int, hr: int, ht: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Hide a (2 hr + 1) x (2 ht + 1) patch around every grid point (offset oy, ox; stride STRIDE).  The hidden pixels
    take the values of another frame of the batch, turned by a random angle: the right noise statistics, no information
    on the target frame.  x: (b, 1, nr, nth).  -> (input, mask of the target pixels)."""
    b, c, h, w = x.shape
    m = torch.zeros(1, 1, h, w, dtype=torch.bool, device=x.device)
    cen = torch.zeros_like(m)
    for dy in range(-hr, hr + 1):
        yy = torch.arange(oy + dy, h, STRIDE, device=x.device)
        yy = yy[yy >= 0]
        for dx in range(-ht, ht + 1):
            xx = torch.arange(ox + dx, w + ox + dx, STRIDE, device=x.device) % w
            m[..., yy[:, None], xx[None, :]] = True
            if dy == 0 and dx == 0:
                cen[..., yy[:, None], xx[None, :]] = True
    donor = torch.roll(torch.roll(x, 1, 0), int(torch.randint(0, w, (1,))), -1)
    return torch.where(m, donor, x), cen


def train_patch(
    X: np.ndarray,
    hr: int = 3,
    ht: int = 1,
    seed: int = 0,
    epochs: int = 30,
    bs: int = 32,
    lr: float = 2e-3,
    net_fn: Callable = BigNet,
    reps: int = 4,
) -> Callable[[np.ndarray], np.ndarray]:
    """Train on flattened polar frames X (n, nr, nth) and return ``apply(V)``, which predicts every pixel of V with its
    own patch hidden (STRIDE^2 passes per frame)."""
    assert 2 * hr + 1 < STRIDE and 2 * ht + 1 < STRIDE, "patch must be smaller than the grid stride"
    torch.manual_seed(seed)
    model = Model(net_fn().to(DEV), "mse", True)
    opt = torch.optim.Adam(model.net.parameters(), lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tx = torch.tensor(X).unsqueeze(1).to(DEV)
    nth = X.shape[-1]
    for _ in range(epochs):
        model.net.train()
        p = torch.randperm(len(tx))
        for _rep in range(reps):
            for i in range(0, len(tx), bs):
                x = torch.roll(tx[p[i : i + bs].to(DEV)], int(torch.randint(0, nth, (1,))), -1)
                xin, cen = hide(
                    x, int(torch.randint(0, STRIDE, (1,))), int(torch.randint(0, STRIDE, (1,))), hr, ht
                )
                loss = ((model(xin) - x).pow(2) * cen).sum() / (cen.sum() * len(x))
                opt.zero_grad()
                loss.backward()
                opt.step()
        sch.step()
    model.net.eval()

    def apply(V: np.ndarray, bsz: int = 128) -> np.ndarray:
        out = np.zeros(V.shape, np.float32)
        with torch.no_grad():
            for i in range(0, len(V), bsz):
                x = torch.tensor(V[i : i + bsz]).unsqueeze(1).to(DEV)
                o = torch.zeros_like(x)
                for oy in range(STRIDE):
                    for ox in range(STRIDE):
                        xin, cen = hide(x, oy, ox, hr, ht)
                        o = torch.where(cen, model(xin), o)
                out[i : i + bsz] = o[:, 0].cpu().numpy()
        return out

    return apply
