"""Polar stacks, binomial splitting, flattening and half-difference noise normalisation.

Binomial thinning N_A ~ Bin(N, 1/2), N_B = N - N_A gives two independent Poisson halves only for
INTEGER detector counts, so the split happens on the clean frames BEFORE seam inpainting and the
(interpolating) polar unroll; each half is then unrolled on its own.
"""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Tuple

import h5py
import numpy as np

from .config import CROP, SEAM_HALF_WIDTH, SEAM_INDEX, Dataset
from .geometry import AreaPolar, SeamGeometry, polar_coords, to_polar
from .ingest import cell2_bad_mask, cell2_pattern_polar, quad_expand


class DoseFile:
    """A scanNN_clean.h5 file: crop around the reference centre, per-frame roll and seam geometry."""

    def __init__(self, path: Path, ds: Dataset):
        self.path, self.ds = Path(path), ds
        with h5py.File(self.path, "r") as f:
            self.CY, self.CX = float(f.attrs["ref_cy"]), float(f.attrs["ref_cx"])
            cy, cx = f["centre_y"][:], f["centre_x"][:]
            self.n = f["frames"].shape[0]
        self.shift = np.stack([np.round(self.CY - cy).astype(int), np.round(self.CX - cx).astype(int)], 1)
        self.seam = SeamGeometry(
            CROP, SEAM_INDEX - int(self.CY) + CROP, SEAM_INDEX - int(self.CX) + CROP, SEAM_HALF_WIDTH
        )
        self.coords = polar_coords(CROP, CROP, ds.rmin, ds.nr, ds.nth)
        self.area = AreaPolar(
            (2 * CROP, 2 * CROP), CROP, CROP, ds.rmin, ds.nr, ds.nth
        )  # counts-preserving (v3)
        self._win = (
            slice(int(self.CY) - CROP, int(self.CY) + CROP),
            slice(int(self.CX) - CROP, int(self.CX) + CROP),
        )

    def frame(self, f: h5py.File, i: int) -> np.ndarray:
        """Cropped (2 CROP, 2 CROP) counts of frame i (uint16)."""
        return f["frames"][(i,) + self._win]

    def polar(self, counts: np.ndarray, i: int) -> np.ndarray:
        """Seam-inpainted, counts-preserving polar unroll (nr, nth) of cropped counts belonging to frame i."""
        return self.area(self.seam.inpaint(counts.astype(float), tuple(self.shift[i])))

    def polar_all(self, idx: Optional[np.ndarray] = None) -> np.ndarray:
        """Polar stack (n, nr, nth) float32 of the full-dose frames."""
        idx = np.arange(self.n) if idx is None else np.asarray(idx)
        with h5py.File(self.path, "r") as f:
            return np.stack([self.polar(self.frame(f, i).astype(np.float32), i) for i in idx]).astype(
                np.float32
            )

    def split_then_polar(self, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
        """Binomial halves of every frame's integer counts, each inpainted and unrolled: (A, B) float32."""
        rng = np.random.default_rng(seed)
        P1 = np.empty((self.n, self.ds.nr, self.ds.nth), np.float32)
        P2 = np.empty_like(P1)
        with h5py.File(self.path, "r") as f:
            for i in range(self.n):
                k = self.frame(f, i).astype(np.int64)
                a = rng.binomial(k, 0.5)
                P1[i], P2[i] = self.polar(a, i), self.polar(k - a, i)
        return P1, P2


def split_polar_cell2(raw_path: Path, stride: int = 4, seed: int = 0) -> np.ndarray:
    """cell2: binomial-split the int64 raw counts of every ``stride``-th scan row, then quad-expand,
    zero bad pixels, centre, inpaint and unroll each half -> (2, rows * NX, 105, 192) float32."""
    rng = np.random.default_rng(seed)
    bad = cell2_bad_mask(str(raw_path))
    with h5py.File(raw_path, "r") as f:
        I = f["intensity"]
        NY, NX = I.shape[:2]
        rows = list(range(0, NY, stride))
        P = None
        for j, iy in enumerate(rows):
            raw = I[iy].astype(np.int64)
            a = rng.binomial(raw, 0.5)
            for h, half in enumerate((a, raw - a)):
                row = quad_expand(half.astype(np.float32))
                row[:, bad] = 0.0
                for ix in range(NX):
                    p, _ = cell2_pattern_polar(row[ix], bad)
                    if P is None:
                        P = np.zeros((2, len(rows), NX) + p.shape, np.float32)
                    P[h, j, ix] = p
    return P.reshape(2, -1, *P.shape[-2:])


def flatten(X: np.ndarray) -> np.ndarray:
    """Subtract the azimuthal median at each radius, divide by the per-frame SD (dimensionless)."""
    Y = X - np.median(X, axis=2, keepdims=True)
    return Y / np.maximum(Y.std(axis=(1, 2), keepdims=True), 1e-6)


def noise_norm(halfdiff: np.ndarray, ring: np.ndarray, out: np.ndarray) -> np.ndarray:
    """Per-pixel noise SD map from half differences (n, S, S): 1.4826 MAD over each 1-px ring.

    ``ring`` is the integer radius map, ``out`` the untrusted pixels (set to 1)."""
    sd = np.array(
        [
            1.4826 * np.median(np.abs(halfdiff[:, ring == k])) if (ring == k).any() else 1
            for k in range(ring.max() + 1)
        ]
    )
    norm = np.where(out, 1, sd[ring])
    norm[norm <= 0] = 1
    return norm
