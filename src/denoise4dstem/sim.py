"""Ground-truth 4D-STEM data sets of cellulose built from the multislice library (sim/abtem_library.py).

Specimen (H x W probe positions, the scan-01 raster with 12 extra rows):
  * crystalline regions: a smooth random field thresholded to cover COVER of the positions; the rest are
    amorphous-only (the true negatives, used to set every detection threshold at a measured false-alarm rate);
  * fibril direction: a smooth random direction field (correlation ~5 positions), i.e. orientation domains;
  * arc strength: log-normal per position (sd LOGSD) - easy and hard frames side by side;
  * crossings: a fraction CROSS of the crystalline positions holds a second fibril population rotated by 45-90 deg
    (two pairs of arcs; a single c2 axis cannot describe it, a peak finder must find both).
A position's noiseless pattern is  g * dose * [ background(r) + KAPPA * sum_p a_p Rot(L_kp, alpha_p - 90) ]:
L_k is a library column (fibril axis along the detector y axis, so its equatorial arcs sit at theta = 90 deg),
Rot turns it about the pattern centre so the arcs sit at theta = alpha_p; background(r) is the MEASURED scan-01
azimuthal-median profile (counts per detector px: amorphous matrix + inelastic + diffuse); g ~ N(1, GAIN_SD).
Noise: Poisson counts per detector px, binomial halves split on the integer counts, each unrolled to the scan-01
polar grid exactly as the real data (counts-preserving AreaPolar, rmin 36, 68 x 180; v2 used bilinear).  A second, independent exposure of the same
specimen is drawn for scan-to-scan N2N.  KAPPA is set so that flattening + Gaussian sigma 3 detects the (200) arc
in about 70 % of crystalline frames at dose 1 (scan 1 detects 69 % of all frames).
Ring windows: "110" = the merged (1-10)/(110) peak at r = 44 px, "200" at r = 64 px (library equatorial maxima).
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from .geometry import AreaPolar, polar_coords, to_polar

SIM = Path(__file__).resolve().parents[2] / "sim"
H, W = 60, 48
S, C0 = 240, 120
RMIN, NR, NTH = 36, 68, 180
R110, R200 = 44.0, 64.0
COVER, LOGSD, CROSS, GAIN_SD = 0.70, 0.5, 0.15, 0.02
DOSES = (2.0, 1.0, 0.5, 0.25, 0.125, 0.0625)
KAPPA_FILE = SIM / "kappa.json"  # counts per unit library intensity; written by scripts/30_sim_calibrate.py
KAPPA = float(__import__("json").load(open(KAPPA_FILE))["kappa"]) if KAPPA_FILE.exists() else 3.0e4


@dataclass
class Specimen:
    """The simulated specimen: which positions are crystalline, their arc directions and strengths."""

    present: np.ndarray  # (n,) bool, crystalline
    alpha: np.ndarray  # (n, 2) arc azimuth of populations 1, 2 (deg, mod 180; NaN = none)
    amp: np.ndarray  # (n, 2) arc strength
    lib: np.ndarray  # (n, 2) library column index
    gain: np.ndarray  # (n,)


def _field(rng, sigma):
    f = gaussian_filter(rng.standard_normal((H, W)), sigma, mode="wrap")
    return (f - f.mean()) / f.std()


def specimen_smooth(seed: int = 7, n_lib: int = 48) -> Specimen:
    """v1 specimen (smooth random direction field); kept for reference."""
    rng = np.random.default_rng(seed)
    cov = _field(rng, 3.0)
    present = (cov > np.quantile(cov, 1 - COVER)).ravel()
    u, v = _field(rng, 5.0), _field(rng, 5.0)
    a1 = (np.degrees(0.5 * np.arctan2(v, u)).ravel()) % 180
    n = H * W
    cross = present & (rng.random(n) < CROSS)
    a2 = np.where(cross, (a1 + rng.choice([-1, 1], n) * rng.uniform(45, 90, n)) % 180, np.nan)
    amp = np.exp(rng.normal(0, LOGSD, n))
    A = np.stack([np.where(present, amp, 0.0), np.where(cross, amp, 0.0)], 1)
    A[cross] *= np.sqrt(0.5)  # a crossing shares the crystalline material
    return Specimen(
        present,
        np.stack([np.where(present, a1, np.nan), a2], 1),
        A,
        rng.integers(0, n_lib, (n, 2)),
        rng.normal(1, GAIN_SD, n),
    )


# v2 specimen: three orientation domains with sharp, wavy boundaries, like the real field (scan 1: fibrils at 145 deg
# in the bulk, 65 deg in a band along the top), plus single-position grains of random orientation (an undersampled
# scan: the step is far larger than the probe, so a position need not resemble its neighbours).
FIBRIL_DEG = (65.0, 145.0, 100.0)  # fibril direction of domains top band / bulk / lower-right wedge
TWIST_SD, GRAIN, CROSS_RAND = 3.0, 0.04, 0.05


def specimen(seed: int = 7, n_lib: int = 48) -> Specimen:
    """Build the simulated specimen: three orientation domains, isolated grains, crossings, amorphous gaps."""
    rng = np.random.default_rng(seed)
    n = H * W
    yy, xx = np.mgrid[:H, :W].astype(float)
    cov = _field(rng, 3.0)
    present = (cov > np.quantile(cov, 1 - COVER)).ravel()
    wig = 2.0 * _field(rng, 4.0)
    dom = np.ones((H, W), int)  # bulk
    dom[yy < 14 + wig] = 0  # top band
    dom[(xx - W) * 0.9 + (yy - H) * 0.75 + 30 + 1.5 * wig > 0] = 2  # lower-right wedge
    fib = np.array(FIBRIL_DEG)[dom] + TWIST_SD * _field(rng, 6.0)
    a1 = ((fib - 90.0) % 180).ravel()  # arc azimuth = fibril direction - 90
    grain = present & (rng.random(n) < GRAIN)
    a1[grain] = rng.uniform(0, 180, grain.sum())
    # crossings: positions on a domain boundary hold both domains' fibrils, plus a few random ones
    d = dom.copy()
    nb = np.full((H, W), -1)
    for sy, sx in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        s = np.roll(d, (sy, sx), (0, 1))
        ok = np.ones((H, W), bool)
        if sy:
            ok[(0 if sy > 0 else -1), :] = False
        if sx:
            ok[:, (0 if sx > 0 else -1)] = False
        nb = np.where(ok & (s != d) & (nb < 0), s, nb)
    nb = nb.ravel()
    cross = present & ~grain & ((nb >= 0) | (rng.random(n) < CROSS_RAND))
    a_other = np.where(
        nb >= 0,
        (np.array(FIBRIL_DEG)[np.maximum(nb, 0)] - 90.0) % 180,
        (a1 + rng.choice([-1, 1], n) * rng.uniform(45, 90, n)) % 180,
    )
    a2 = np.where(cross, a_other, np.nan)
    amp = np.exp(LOGSD * (0.9 * _field(rng, 2.0).ravel() + 0.44 * rng.standard_normal(n)))
    A = np.stack([np.where(present, amp, 0.0), np.where(cross, amp, 0.0)], 1)
    A[cross] *= np.sqrt(0.5)  # a crossing shares the crystalline material
    return Specimen(
        present,
        np.stack([np.where(present, a1, np.nan), a2], 1),
        A,
        rng.integers(0, n_lib, (n, 2)),
        rng.normal(1, GAIN_SD, n),
    )


MOSAIC_DEG = 5.0  # extra in-plane orientation spread of the fibrils inside one probe (Gaussian sd)


def load_library(name: str = "abtem_library.npz", mosaic: float = MOSAIC_DEG) -> np.ndarray:
    """Multislice columns, each averaged over in-plane rotations N(0, mosaic): one 16-nm column holds only a few
    crystallites, whose discrete spots would otherwise appear as split 'triplet' peaks; the probe samples a
    population of fibrils with a few degrees of spread (cached to sim/<name>_mosaic<deg>.npz)."""
    L = np.load(SIM / name)["patterns"].astype(np.float32)
    if not mosaic:
        return L
    cache = SIM / ("%s_mosaic%g.npz" % (name[:-4], mosaic))
    if cache.exists():
        return np.load(cache)["patterns"]
    t = np.linspace(-2.5 * mosaic, 2.5 * mosaic, 21)
    w = np.exp(-(t**2) / 2 / mosaic**2)
    w /= w.sum()
    M = np.stack([sum(wi * rotate(P, ti) for wi, ti in zip(w, t)) for P in L]).astype(np.float32)
    np.savez(cache, patterns=M, mosaic=mosaic)
    return M


def background_cart() -> np.ndarray:
    """Measured diffuse background of scan 1 (radial profile) on the Cartesian detector grid."""
    z = np.load(SIM / "background_scan01.npz")
    yy, xx = np.mgrid[:S, :S] - C0
    return np.interp(np.hypot(yy, xx), z["r"], z["bg"]).astype(np.float32)


_YY, _XX = np.mgrid[:S, :S] - C0
_RR, _TT = np.hypot(_YY, _XX), np.arctan2(_XX, _YY)


def rotate(P: np.ndarray, deg: float) -> np.ndarray:
    """Pattern turned by ``deg`` in the theta sense (a feature at theta moves to theta + deg)."""
    t = _TT - np.deg2rad(deg)
    return map_coordinates(P, [C0 + _RR * np.cos(t), C0 + _RR * np.sin(t)], order=1, mode="constant")


def signal(sp: Specimen, L: np.ndarray, i: int) -> np.ndarray:
    """Noiseless crystalline part of frame i (library units, before KAPPA)."""
    out = np.zeros((S, S), np.float32)
    for p in range(2):
        if sp.amp[i, p] > 0:
            out += sp.amp[i, p] * rotate(L[sp.lib[i, p]], sp.alpha[i, p] - 90.0)
    return out


COORDS = polar_coords(C0, C0, RMIN, NR, NTH)


AREA = AreaPolar(
    (S, S), C0, C0, RMIN, NR, NTH
)  # counts-preserving unroll (v3); bilinear: to_polar(img, COORDS)


def polar(img: np.ndarray) -> np.ndarray:
    """Counts-preserving polar unroll of one Cartesian frame (the grid used for the real data)."""
    return AREA(img)


def truth_polar(sp: Specimen, L: np.ndarray, kappa: float = KAPPA) -> Tuple[np.ndarray, np.ndarray]:
    """(signal, background) polar stacks at dose 1, gain included: rate = dose * (bg + sig)."""
    bg = polar(background_cart())
    sig = np.stack([polar(kappa * signal(sp, L, i)) for i in range(len(sp.gain))])
    return sig * sp.gain[:, None, None], bg[None] * sp.gain[:, None, None]


def realise(
    sp: Specimen, L: np.ndarray, dose: float, seed: int, kappa: float = KAPPA, idx: np.ndarray | None = None
) -> Dict[str, np.ndarray]:
    """Poisson exposures at ``dose``: binomial halves A, B of exposure 1 and the full exposure 2, polar float32."""
    rng = np.random.default_rng(seed)
    bg = background_cart()
    idx = np.arange(len(sp.gain)) if idx is None else idx
    out = {k: np.empty((len(idx), NR, NTH), np.float32) for k in ("A", "B", "X2")}
    for j, i in enumerate(idx):
        lam = dose * sp.gain[i] * (bg + kappa * signal(sp, L, i))
        k = rng.poisson(lam)
        a = rng.binomial(k, 0.5)
        out["A"][j], out["B"][j], out["X2"][j] = (
            polar(a.astype(np.float32)),
            polar((k - a).astype(np.float32)),
            polar(rng.poisson(lam).astype(np.float32)),
        )
    return out
