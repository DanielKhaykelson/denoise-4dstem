"""Noise2Noise in polar coordinates: network, even-harmonic fold, one trainer, k-fold helpers.

Net: 3 x (3x3 conv + GELU) with 32 channels + 1x1 conv (18,849 parameters), circular padding in
theta and replicate padding in r.  ``even_project`` zeroes the odd azimuthal harmonics (Friedel
symmetry: the sample only produces even ones).  Plain tensor batching, no DataLoader.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as Fn

DEV = "cuda" if torch.cuda.is_available() else "cpu"
EPS_RATE = 1e-4


class Net(nn.Module):
    """Small CNN, circular in theta (last axis), replicate in r."""

    def __init__(self, ch: int = 32, cin: int = 1):
        super().__init__()

        def blk(i: int, o: int) -> nn.Module:
            return nn.Sequential(nn.Conv2d(i, o, 3, padding=0), nn.GELU())

        self.b1, self.b2, self.b3 = blk(cin, ch), blk(ch, ch), blk(ch, ch)
        self.out = nn.Conv2d(ch, 1, 1)

    @staticmethod
    def pad(x: torch.Tensor) -> torch.Tensor:
        """Circular padding in azimuth, edge replication in radius (the polar frame wraps in theta only)."""
        x = torch.cat([x[..., -1:], x, x[..., :1]], -1)
        return Fn.pad(x, (0, 0, 1, 1), mode="replicate")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoised frame from the input frame(s)."""
        for b in (self.b1, self.b2, self.b3):
            x = b(self.pad(x))
        return self.out(x)


class BigNet(nn.Module):
    """Ablation: 7 dilated 3x3 conv layers (dilation 1,2,4,8,4,2,1), 64 channels (~222k parameters),
    receptive field 45 px instead of 7; same circular-theta / replicate-r padding."""

    DIL = (1, 2, 4, 8, 4, 2, 1)

    def __init__(self, ch: int = 64, cin: int = 1):
        super().__init__()
        self.convs = nn.ModuleList(
            [nn.Conv2d(cin if i == 0 else ch, ch, 3, dilation=d) for i, d in enumerate(self.DIL)]
        )
        self.out = nn.Conv2d(ch, 1, 1)

    @staticmethod
    def pad(x: torch.Tensor, d: int) -> torch.Tensor:
        """Circular padding in azimuth, edge replication in radius (the polar frame wraps in theta only)."""
        x = torch.cat([x[..., -d:], x, x[..., :d]], -1)
        return Fn.pad(x, (0, 0, d, d), mode="replicate")

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Denoised frame from the input frame(s)."""
        for c, d in zip(self.convs, self.DIL):
            x = Fn.gelu(c(self.pad(x, d)))
        return self.out(x)


def even_project(x: torch.Tensor) -> torch.Tensor:
    """Zero the odd azimuthal harmonics (rFFT along the last axis)."""
    F = torch.fft.rfft(x, dim=-1)
    k = torch.arange(F.shape[-1], device=F.device)
    return torch.fft.irfft(F * (k % 2 == 0), n=x.shape[-1], dim=-1)


@dataclass
class Model:
    """A trained network and how to apply it."""

    net: Net
    loss: str = "mse"  # "mse": output = proj(net(x)); "poisson": rate = proj(softplus(net(x))) + 1e-4
    fold: bool = True

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        proj = even_project if self.fold else (lambda v: v)
        if self.loss == "poisson":
            return proj(Fn.softplus(self.net(x))) + EPS_RATE
        return proj(self.net(x))


def fit(
    X: np.ndarray,
    Y: Optional[np.ndarray],
    step: Callable[[Model, torch.Tensor, Optional[torch.Tensor]], torch.Tensor],
    model: Model,
    seed: int = 0,
    epochs: int = 30,
    bs: int = 32,
    lr: float = 2e-3,
    net_fn: Optional[Callable[[], nn.Module]] = None,
) -> Model:
    """Generic loop: Adam lr, cosine schedule over ``epochs``, batches of ``bs``, one random theta
    roll per batch (rotation augmentation).  ``step`` returns the batch loss."""
    torch.manual_seed(seed)
    model.net = (net_fn or Net)().to(DEV)
    opt = torch.optim.Adam(model.net.parameters(), lr)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    tx = torch.tensor(X)
    tx = tx.unsqueeze(1) if tx.ndim == 3 else tx  # (n, C, nr, nth): C input channels
    ty = torch.tensor(Y).unsqueeze(1) if Y is not None else None
    if (
        DEV == "cuda" and tx.nbytes + (ty.nbytes if ty is not None else 0) < 3e9
    ):  # keep the set on the GPU (speed only)
        tx = tx.to(DEV)
        ty = ty.to(DEV) if ty is not None else None
    nth = X.shape[-1]
    for _ in range(epochs):
        model.net.train()
        p = torch.randperm(len(tx))
        for i in range(0, len(tx), bs):
            j = p[i : i + bs].to(tx.device)
            sh = int(torch.randint(0, nth, (1,)))
            x = torch.roll(tx[j].to(DEV), sh, -1)
            y = torch.roll(ty[j].to(DEV), sh, -1) if ty is not None else None
            loss = step(model, x, y)
            opt.zero_grad()
            loss.backward()
            opt.step()
        sch.step()
    model.net.eval()
    return model


def _pair_step(model: Model, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    out = model(x)
    if model.loss == "poisson":
        return (out - y * torch.log(out)).mean()
    return (out - y).pow(2).mean()


def train(
    X: np.ndarray,
    Y: np.ndarray,
    loss: str = "mse",
    fold: bool = True,
    seed: int = 0,
    epochs: int = 30,
    net_fn: Optional[Callable[[], nn.Module]] = None,
    sym: bool = False,
) -> Model:
    """Noise2Noise f: X -> Y.  ``loss='mse'`` on flattened stacks, ``'poisson'`` (NLL lam - y log lam)
    on unflattened counts.  X, Y: (n, nr, nth) float32 (X may be (n, C, nr, nth)).  ``sym``: also train Y -> X
    (both directions of every pair; X and Y must have the same shape)."""
    if sym:
        X, Y = np.concatenate([X, Y]), np.concatenate([Y, X])
    return fit(X, Y, _pair_step, Model(None, loss, fold), seed=seed, epochs=epochs, net_fn=net_fn)


def predict(model: Model, X: np.ndarray, bs: int = 256) -> np.ndarray:
    """Apply a model to (n, nr, nth); Poisson models return the (unflattened) rate."""
    o = np.zeros((len(X),) + X.shape[-2:], np.float32)
    with torch.no_grad():
        for i in range(0, len(X), bs):
            t = torch.tensor(X[i : i + bs])
            t = t.unsqueeze(1) if t.ndim == 3 else t
            o[i : i + bs] = model(t.to(DEV)).cpu().numpy()[:, 0]
    return o


def kfold_by_row(
    nA: np.ndarray, nB: np.ndarray, W: int, apply: Dict[str, np.ndarray]
) -> Dict[str, np.ndarray]:
    """2-fold by scan-row parity: net f (seed f) trains on rows with parity != f (A -> B) and predicts
    every array in ``apply`` (same frame order as nA) on rows with parity f, so no frame is seen by
    the net that denoises it."""
    row = np.arange(len(nA)) // W
    out = {k: np.zeros_like(v) for k, v in apply.items()}
    for f in range(2):
        m = train(nA[row % 2 != f], nB[row % 2 != f], seed=f)
        te = np.flatnonzero(row % 2 == f)
        for k, v in apply.items():
            out[k][te] = predict(m, v[te])
    return out


def full_field_cell2(
    nA: np.ndarray,
    nB: np.ndarray,
    F_full: np.ndarray,
    W: int,
    stride: int = 4,
    apply_split: Optional[Dict[str, np.ndarray]] = None,
) -> Tuple[np.ndarray, Dict[str, np.ndarray]]:
    """cell2: nets trained on the split rows (every ``stride``-th scan row), 2-fold by split-row parity,
    applied to the FULL field F_full (H*W frames): a split row gets the net that did not train on it;
    the never-split rows get net 0.  ``apply_split`` arrays (split-row order) are predicted as in
    ``kfold_by_row``.  Returns (D_full, predictions on apply_split)."""
    srow = np.arange(len(nA)) // W
    row = np.arange(len(F_full)) // W
    D = np.zeros_like(F_full)
    out = {k: np.zeros_like(v) for k, v in (apply_split or {}).items()}
    for f in range(2):
        m = train(nA[srow % 2 != f], nB[srow % 2 != f], seed=f)
        sel = np.flatnonzero(
            ((row % stride == 0) & ((row // stride) % 2 == f)) | ((row % stride != 0) & (f == 0))
        )
        D[sel] = predict(m, F_full[sel])
        te = np.flatnonzero(srow % 2 == f)
        for k, v in (apply_split or {}).items():
            out[k][te] = predict(m, v[te])
    return D, out
