"""2D peak finding with the Rose criterion on Cartesian patterns, with no prior on radius or direction.

Response D = Gaussian(3 px) - Gaussian(6 px) of the Cartesian pattern (masked at the hole and the edge).
Noise sigma(r) = 1.4826 x MAD of D over all pixels at radius r, pooled over all patterns of the stack.
Peak: local maximum (9 x 9 px) of D with D >= rose x sigma(r).  Pair: two peaks at the same radius (+-5 px) on
opposite sides (180 +- 20 deg).
"""

import numpy as np
from scipy.ndimage import maximum_filter, uniform_filter1d

from denoise4dstem.filters import masked_gaussian
from denoise4dstem.geometry import Cart


class Finder:
    def __init__(self, rmin, nr, nth, rmax=92):
        self.C = C = Cart(float(rmin), nr, nth, int(min(rmin + nr - 2, 94)))
        self.cen = C.r.shape[0] / 2
        self.valid = (~C.out) & (C.r >= rmin + 4) & (C.r <= rmax - 4)
        self.g1, self.g2 = masked_gaussian(~C.out, 3.0), masked_gaussian(~C.out, 6.0)
        yy, xx = np.mgrid[0 : C.r.shape[0], 0 : C.r.shape[1]]
        self.ang = np.degrees(np.arctan2(yy - self.cen + 0.5, xx - self.cen + 0.5))
        self.rbin = np.clip(np.round(C.r).astype(int), 0, 127)
        self.vy, self.vx = np.nonzero(self.valid)
        vr = self.rbin[self.vy, self.vx]
        self.order = np.argsort(vr)
        self.edges = np.searchsorted(vr[self.order], np.arange(129))

    def response(self, X):
        D = np.empty((len(X), len(self.vy)), np.float32)
        for i in range(len(X)):
            im = self.C(X[i].astype(np.float32))
            D[i] = (self.g1(im) - self.g2(im))[self.vy, self.vx]
        return D

    def sigma(self, D):
        sig = np.full(128, np.nan)
        for r in range(128):
            sel = self.order[self.edges[r] : self.edges[r + 1]]
            if len(sel):
                v = D[:, sel].ravel()
                sig[r] = 1.4826 * np.median(np.abs(v - np.median(v)))
        ok = np.isfinite(sig)
        sig[ok] = uniform_filter1d(sig[ok], 3, mode="nearest")
        return sig

    def peaks(self, D, sig, rose=5.0):
        """-> list over patterns of dict(y, x, r, az (deg, image angle), snr, pair)."""
        sm = sig[self.rbin]
        full = np.full(self.C.r.shape, -np.inf, np.float32)
        out = []
        for i in range(len(D)):
            full[self.vy, self.vx] = D[i]
            pk = (full == maximum_filter(full, 9)) & self.valid & (full >= rose * sm)
            y, x = np.nonzero(pk)
            r, a = self.C.r[y, x], self.ang[y, x]
            pair = np.zeros(len(y), bool)
            for j in range(len(y)):
                da = np.abs((a - a[j] + 180) % 360 - 180)
                pair[j] = np.any((np.abs(da - 180) < 20) & (np.abs(r - r[j]) < 5))
            out.append(dict(y=y, x=x, r=r, az=a, snr=full[y, x] / sm[y, x], pair=pair))
        return out

    def __call__(self, X, rose=5.0):
        D = self.response(X)
        return self.peaks(D, self.sigma(D), rose)
