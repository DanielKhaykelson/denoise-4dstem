"""Orientation from the second azimuthal harmonic (c2), its significance, and scoring of denoisers.

Azimuths are arc azimuths in deg on [0, 180) (fibre axis = arc azimuth - 90).  A polar band is the
mean over r +- 3 px around a ring radius (px).
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
from scipy.ndimage import map_coordinates

from .config import CROP
from .geometry import SeamGeometry


def band_coeffs(P: np.ndarray, rmin: float, r: float, half: int = 3) -> np.ndarray:
    """rFFT along theta of the (mean-removed) r +- half band of a polar stack (n, nr, nth)."""
    k = int(round(r - rmin))
    p = P[:, max(k - half, 0) : k + half + 1].mean(1)
    return np.fft.rfft(p - p.mean(-1, keepdims=True), axis=-1)


def axis_deg(c2: np.ndarray) -> np.ndarray:
    """Arc azimuth (deg, 0-180) from a complex c2 coefficient (FFT sign convention)."""
    return (-np.angle(c2) / 2 * 180 / np.pi) % 180


def orient(P: np.ndarray, rmin: float, r: float) -> np.ndarray:
    """Per-frame arc azimuth (deg) from the c2 phase of the band at radius r."""
    return axis_deg(band_coeffs(P, rmin, r)[:, 2])


def c2_zscore(
    nA: np.ndarray, nB: np.ndarray, XA: np.ndarray, XB: np.ndarray, rmin: float, r: float
) -> Tuple[np.ndarray, np.ndarray]:
    """c2 significance of the half average (XA + XB)/2 with noise from the half difference.

    sigma^2 = median|d|^2 / ln2 * (1 + rho)/(1 - rho), d = (c2A - c2B)/2, where rho is the correlation of
    the high harmonics (k 20..60) of the flattened RAW halves nA, nB (charge sharing correlates the
    halves).  Returns (z, azimuth deg)."""
    hA, hB = band_coeffs(nA, rmin, r)[:, 20:61], band_coeffs(nB, rmin, r)[:, 20:61]
    rho = float(
        np.real(hA * np.conj(hB)).mean() / np.sqrt((np.abs(hA) ** 2).mean() * (np.abs(hB) ** 2).mean())
    )
    a2, b2 = band_coeffs(XA, rmin, r)[:, 2], band_coeffs(XB, rmin, r)[:, 2]
    s, d = (a2 + b2) / 2, (a2 - b2) / 2
    return np.abs(s) / np.sqrt(np.median(np.abs(d) ** 2) / np.log(2) * (1 + rho) / (1 - rho)), axis_deg(s)


def c2_cartesian(im: np.ndarray, mask: np.ndarray, theta: np.ndarray) -> complex:
    """c2 of a Cartesian image over ``mask`` (theta: Cart.theta, rad)."""
    return complex((im * np.exp(-2j * theta))[mask].sum())


def dphi(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Axial angle difference |a - b| folded to [0, 90] deg."""
    d = np.abs(a - b) % 180.0
    return np.minimum(d, 180.0 - d)


def orientation_error(phiA: np.ndarray, phiB: np.ndarray, mad: bool = False) -> float:
    """Per-copy orientation error (deg) from two independent measurements of the same frames:
    median|dphi| / sqrt2 (step150) or, with ``mad``, 1.4826 median|dphi| / sqrt2 (step190)."""
    return float((1.4826 if mad else 1.0) * np.median(dphi(phiA, phiB)) / np.sqrt(2))


def ring_corr(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-frame Pearson correlation of two (n, nr, nth) stacks."""
    a = a - a.mean(axis=(1, 2), keepdims=True)
    b = b - b.mean(axis=(1, 2), keepdims=True)
    return (a * b).sum(axis=(1, 2)) / np.maximum(
        np.sqrt((a * a).sum(axis=(1, 2)) * (b * b).sum(axis=(1, 2))), 1e-9
    )


def control_partners(phi: np.ndarray, rng: np.random.Generator, min_dphi: float = 45.0) -> np.ndarray:
    """For each frame, a random other frame whose orientation differs by > min_dphi (itself if none).
    Random partners are not independent: fibrils are aligned over long distances."""
    D = dphi(phi[:, None], phi[None, :])
    return np.array(
        [
            int(rng.choice(np.flatnonzero(D[k] > min_dphi))) if (D[k] > min_dphi).any() else k
            for k in range(len(phi))
        ]
    )


def specificity_gap(P: np.ndarray, B: np.ndarray, ctrl: np.ndarray) -> float:
    """median corr(P, B) - median corr(P, B[ctrl]): position-specific information in an output P."""
    return float(np.median(ring_corr(P, B)) - np.median(ring_corr(P, B[ctrl])))


class JointHarmonics:
    """Two-ring (110 + 200) orientation of a raw frame (step48 selection): seam inpaint, polar r 40..104
    with half-bin azimuths, per-radius flattening, weighted harmonic fit k <= 9; the c2 of both rings
    are combined weighted by 1/noise^2 (noise = rms of odd harmonics k >= 3)."""

    BANDS = {"110": (42.0, 52.0), "200": (58.0, 72.0)}

    def __init__(
        self,
        seam: SeamGeometry,
        r_min: float = 40.0,
        r_max: float = 104.0,
        n_theta: int = 180,
        k_max: int = 9,
    ):
        self.seam, self.k_max = seam, k_max
        self.theta = (np.arange(n_theta) + 0.5) * (360.0 / n_theta)
        t = np.deg2rad(self.theta)
        self.rr = np.arange(r_min, r_max)
        self.ys = CROP + self.rr[:, None] * np.cos(t)[None, :]
        self.xs = CROP + self.rr[:, None] * np.sin(t)[None, :]
        ks = np.arange(1, k_max + 1)
        self.design = np.concatenate(
            [np.ones((n_theta, 1))]
            + [
                np.stack([np.cos(np.deg2rad(k * self.theta)), np.sin(np.deg2rad(k * self.theta))], 1)
                for k in ks
            ],
            1,
        )
        self.noise_k = (ks % 2 == 1) & (ks >= 3)

    def _coeffs(self, frame: np.ndarray, band: str, shift: Tuple[int, int]) -> np.ndarray:
        lo, hi = self.BANDS[band]
        v = map_coordinates(self.seam.inpaint(frame, shift), [self.ys, self.xs], order=1, mode="nearest")
        v = v[(self.rr >= lo) & (self.rr < hi)]
        p = (v / np.maximum(v.mean(1), 1e-9)[:, None]).mean(0)
        w = np.sqrt(np.maximum(v.mean(0), 1e-9))
        return np.linalg.lstsq(self.design * w[:, None], p * w, rcond=None)[0][1:].reshape(self.k_max, 2)

    def phi(self, frame: np.ndarray, shift: Tuple[int, int]) -> float:
        """Joint arc azimuth (deg, 0-180) of one cropped raw frame."""
        f = np.asarray(frame, float)
        cs, ns = [], []
        for b in self.BANDS:
            c = self._coeffs(f, b, shift)
            amp = np.hypot(c[:, 0], c[:, 1])
            cs.append(complex(c[1, 0], c[1, 1]))
            ns.append(float(np.sqrt((amp[self.noise_k] ** 2).mean())))
        w = 1.0 / np.maximum(np.array(ns) ** 2, 1e-24)
        return float((np.rad2deg(np.angle((np.array(cs) * w).sum() / w.sum())) / 2) % 180)
