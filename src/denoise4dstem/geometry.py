"""Detector geometry: chip-seam inpainting, polar unrolling, and polar -> Cartesian.

Conventions (shared by every dataset): theta_j = j * 360/n_theta deg, a polar sample at
(r, theta) sits at detector (y, x) = (cy + r cos theta, cx + r sin theta).  Radii in px.
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np
from scipy.ndimage import map_coordinates


class SeamGeometry:
    """Seam inpainting for a (2 crop, 2 crop) crop centred on the reference centre.

    The chip seam is fixed in detector coordinates; after the integer recentring roll of a
    frame it moves with that roll, so ``inpaint`` takes the frame's ``shift`` (dy, dx).
    Seam pixels are replaced by the mean of the good pixels at the same integer radius
    (masking instead spreads power into azimuthal harmonics that had none).
    """

    def __init__(self, crop: int, seam_y: Optional[float], seam_x: Optional[float], seam_half_width: int = 3):
        self.crop = int(crop)
        self.n = 2 * self.crop
        yy, xx = np.mgrid[0 : self.n, 0 : self.n]
        R = np.hypot(yy - float(self.crop), xx - float(self.crop))
        self.ri = np.clip(R.astype(int), 0, 4 * self.n)
        hw = int(seam_half_width)
        self._rows = (
            np.arange(int(round(seam_y)) - hw, int(round(seam_y)) + hw + 1)
            if seam_y is not None
            else np.array([], int)
        )
        self._cols = (
            np.arange(int(round(seam_x)) - hw, int(round(seam_x)) + hw + 1)
            if seam_x is not None
            else np.array([], int)
        )
        self._nbins = self.ri.max() + 1

    def seam_mask(self, shift: Tuple[int, int] = (0, 0)) -> np.ndarray:
        """Boolean seam mask displaced by the frame's recentring roll (dy, dx) in px."""
        m = np.zeros((self.n, self.n), bool)
        for idx, d, axis in ((self._rows, shift[0], 0), (self._cols, shift[1], 1)):
            j = idx + int(round(d))
            j = j[(j >= 0) & (j < self.n)]
            if j.size:
                if axis == 0:
                    m[j, :] = True
                else:
                    m[:, j] = True
        return m

    def inpaint(self, frame: np.ndarray, shift: Tuple[int, int] = (0, 0)) -> np.ndarray:
        """Seam pixels <- azimuthal mean of their own integer radius (counts)."""
        seam = self.seam_mask(shift)
        if not seam.any():
            return frame
        good = ~seam
        tot = np.bincount(self.ri[good], weights=frame[good], minlength=self._nbins)
        num = np.bincount(self.ri[good], minlength=self._nbins)
        out = frame.astype(np.float64, copy=True)
        out[seam] = (tot / np.maximum(num, 1))[self.ri[seam]]
        return out


def polar_coords(cy: float, cx: float, rmin: float, nr: int, nth: int) -> Tuple[np.ndarray, np.ndarray]:
    """Detector (y, x) sampling coordinates of an (nr, nth) polar grid starting at r = rmin px."""
    rr = np.arange(rmin, rmin + nr)
    t = np.deg2rad(np.arange(nth) * (360.0 / nth))
    return cy + rr[:, None] * np.cos(t)[None, :], cx + rr[:, None] * np.sin(t)[None, :]


def to_polar(img: np.ndarray, coords: Tuple[np.ndarray, np.ndarray], mode: str = "nearest") -> np.ndarray:
    """Bilinear polar unroll; ``mode='constant'`` (cval 0) for cell2, 'nearest' for the dose series."""
    return map_coordinates(img, list(coords), order=1, mode=mode, cval=0.0)


class AreaPolar:
    """Counts-preserving polar unroll on the grid of ``polar_coords``: every detector pixel is split into sub x sub
    sub-pixels, each assigned to the (r, theta) bin whose centre is nearest (r bins 1 px, theta bins 360/nth deg);
    a bin's value is the mean count per detector-pixel area in it.  Unlike bilinear sampling, which at the (200)
    ring (r = 64 px, 180 bins) uses only ~2/3 of the counts and at r = 90 px under 1/2, every count in the
    annulus enters exactly one or two bins."""

    def __init__(
        self, shape: Tuple[int, int], cy: float, cx: float, rmin: float, nr: int, nth: int, sub: int = 4
    ):
        from scipy.sparse import csr_matrix

        H, W = shape
        o = (np.arange(sub) + 0.5) / sub - 0.5
        py, px = np.mgrid[:H, :W]
        pix = (py * W + px).ravel()
        rows, cols = [], []
        for dy in o:
            for dx in o:
                y, x = py.ravel() + dy - cy, px.ravel() + dx - cx
                ir = np.round(np.hypot(y, x) - rmin).astype(int)
                it = np.round(np.arctan2(x, y) / (2 * np.pi / nth)).astype(int) % nth
                k = (ir >= 0) & (ir < nr)
                rows.append(ir[k] * nth + it[k])
                cols.append(pix[k])
        rows, cols = np.concatenate(rows), np.concatenate(cols)
        M = csr_matrix((np.full(len(rows), 1.0 / sub**2), (rows, cols)), shape=(nr * nth, H * W))
        area = np.asarray(M.sum(1)).ravel()
        assert area.min() > 0, "empty polar bin"
        self.M, self.area, self.shape = M, area, (nr, nth)

    def __call__(self, img: np.ndarray) -> np.ndarray:
        return (
            (self.M @ np.asarray(img, np.float64).ravel() / self.area).reshape(self.shape).astype(np.float32)
        )


class Cart:
    """Polar (nr, nth) -> Friedel-averaged Cartesian (2 rmax, 2 rmax) image, centre at (rmax, rmax).

    ``r`` is the radius map (px), ``out`` marks pixels outside the trusted annulus
    (r < rmin + 1 or r > min(rmax, rmin + nr - 2)); they are set to 0.
    """

    def __init__(self, rmin: float, nr: int, nth: int, rmax: int):
        S = 2 * rmax
        yy, xx = np.mgrid[:S, :S] - rmax
        self.rmin, self.nr, self.nth, self.rmax = rmin, nr, nth, rmax
        self.r = np.hypot(yy, xx)
        self.theta = np.arctan2(xx, yy)  # rad, same convention as the polar grid
        t = np.degrees(self.theta) % 360
        self.co = [self.r - rmin, t / (360.0 / nth)]
        self.out = (self.r < rmin + 1) | (self.r > min(rmax, rmin + nr - 2))

    def __call__(self, P: np.ndarray) -> np.ndarray:
        img = map_coordinates(P, self.co, order=1, mode="grid-wrap")
        img[self.out] = 0
        return 0.5 * (img + np.roll(img[::-1, ::-1], 1, axis=(0, 1)))


def display_cart(P: np.ndarray, crop: int, rmin: float) -> np.ndarray:
    """Polar -> (2 crop, 2 crop) Cartesian for display only, NaN outside the annulus (no Friedel average)."""
    nr, nth = P.shape
    yy, xx = np.mgrid[0 : 2 * crop, 0 : 2 * crop]
    rd = np.hypot(yy - crop, xx - crop)
    ang = np.rad2deg(np.arctan2(xx - crop, yy - crop)) % 360
    v = map_coordinates(
        P.astype(np.float32),
        [np.clip(rd - rmin, 0, nr - 1.001), (ang / (360.0 / nth)) % nth],
        order=1,
        mode="grid-wrap",
    )
    return np.where((rd >= rmin) & (rd < rmin + nr), v, np.nan)
