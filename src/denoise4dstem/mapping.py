"""From denoised patterns to a map: the direction of the brightest reflection at every scan position.

Each pattern is smoothed with a 1-px Gaussian and its local maxima are the candidate peaks, as in the usual peak
finding.  The brightest candidate on one of the given rings gives the direction of that position.  A position is kept
only if this peak is brighter than nearly all peaks found *between* the rings anywhere in the scan, where there is no
reflection: the off-ring peaks measure how bright a peak of noise can be.

The patterns returned by ``api.denoise`` are Friedel-averaged, so a reflection and its partner on the opposite side
are one peak here and directions are given modulo 180 degrees.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter


def direction_map(
    cube: np.ndarray,
    rings: Sequence[float],
    tol: float = 6.0,
    rmin: float = 0.0,
    rmax: float = np.inf,
    sigma: float = 1.0,
    noise_percentile: float = 99.0,
) -> Tuple[np.ndarray, np.ndarray, float]:
    """cube: (ny, nx, H, W) denoised patterns centered on the direct beam.  rings: radii (px) of the reflections.
    tol: half-width (px) of the band around each ring.  rmin, rmax: radial range that holds data.

    Returns (azimuth, height, threshold).  azimuth: (ny, nx) direction of the brightest on-ring peak in degrees,
    counter-clockwise from the +x axis of the pattern, modulo 180; NaN where the peak is not above the threshold.
    height: (ny, nx) height of that peak.  threshold: the ``noise_percentile`` of the brightest off-ring peaks.
    The fiber axis of a fiber reflection such as cellulose (200) is perpendicular to the azimuth: (azimuth + 90) % 180.
    """
    ny, nx, H, W = cube.shape
    cy, cx = (H - 1) / 2, (W - 1) / 2
    y, x = np.mgrid[:H, :W]
    r = np.hypot(y - cy, x - cx)
    az = np.degrees(np.arctan2(-(y - cy), x - cx)) % 180
    inside = (r >= rmin) & (r <= min(rmax, min(cy, cx)))
    on = np.zeros_like(inside)
    for q in rings:
        on |= np.abs(r - q) <= tol
    on &= inside
    off = inside & ~on
    assert on.any() and off.any(), "the rings and the gaps between them must both lie inside rmin..rmax"
    azimuth = np.full((ny, nx), np.nan)
    height = np.zeros((ny, nx))
    noise = np.zeros((ny, nx))
    for i in range(ny):
        for j in range(nx):
            im = gaussian_filter(np.asarray(cube[i, j], np.float32), sigma)
            peak = im == maximum_filter(im, size=9)
            a = np.where(peak & on, im, -np.inf)
            k = int(np.argmax(a))
            height[i, j], azimuth[i, j] = a.flat[k], az.flat[k]
            noise[i, j] = np.where(peak & off, im, -np.inf).max()
    threshold = float(np.percentile(noise[np.isfinite(noise)], noise_percentile))
    azimuth[~(height > threshold)] = np.nan
    return azimuth, height, threshold


def angle_difference(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """difference between two directions (degrees, modulo 180), in 0..90."""
    return np.abs((np.asarray(a) - np.asarray(b) + 90) % 180 - 90)
