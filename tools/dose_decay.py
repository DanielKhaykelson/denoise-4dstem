"""How fast does your specimen lose its diffraction?  Critical dose from repeated scans of the same area.

Give the scans in the order they were recorded and the dose of ONE scan.  For every frame the tool measures the
strength of the arcs on a ring of radius --peak: the second angular harmonic |c2| of the ring, i.e. the non-isotropic
part, whatever direction the arcs point in (the ring average itself is dominated by amorphous background).  Noise
biases |c2|^2 upwards, and charge sharing biases any product of two halves of the same counts, so c2 is estimated
twice, from two interleaved sets of 10-degree sectors separated by guard bins; Re(c2_set1 * conj(c2_set2)) shares no
pixel and no electron, so its mean over frames is the noise-free arc power.  Arc amplitude per scan = sqrt(mean
power); then A(D) = A0 exp(-D / Dc) (optionally + a floor) against accumulated dose.  Dc = critical dose (1/e left).

Usage (just give the paths):
    python tools/dose_decay.py scan1.h5 --dose 4.5 --profile-only        # step 1: arc strength vs radius, find peaks
    python tools/dose_decay.py scan1.h5 scan2.h5 scan3.h5 --dose 4.5 --peak 64
    python tools/dose_decay.py all.h5::scan_01 all.h5::scan_02 --dose 4.5 --peak 64 --peak 45
    python tools/dose_decay.py "scans/*.h5" --dose 4.5 --peak 64 --out results/
  --dose   e-/A^2 per scan (all equal), or a comma list per scan     --peak  ring radius in pixels (repeatable)
  --width  ring half-width in pixels (default 3)                       --centre cy cx  (default: bright-field centroid)
  --floor  fit A0 exp(-D/Dc) + A_inf
Data: .h5/.hdf5 (file.h5::dataset, default the largest 3D/4D dataset), .npy or .npz; (n, H, W) or (ny, nx, H, W).
Outputs: a printed table, <out>/dose_decay.json and <out>/dose_decay.png.  Errors: jackknife over 20 frame blocks.
"""

import argparse
import glob
import json
from pathlib import Path

import numpy as np
from scipy.optimize import curve_fit

from charge_sharing import open_frames

N_BLOCKS = 20
NBIN = 180  # 2-degree azimuthal bins
SECTOR = 5  # 5 bins = 10-degree sectors, alternating between the two sets
GUARD = 1  # bins dropped at each sector edge (no electron is shared between the sets)


def find_centre(mean):
    from scipy.ndimage import gaussian_filter

    g = gaussian_filter(mean, 2)
    m = g > 0.5 * g.max()
    yy, xx = np.nonzero(m)
    w = g[m]
    return float((yy * w).sum() / w.sum()), float((xx * w).sum() / w.sum())


class Ring:
    """Pixels of an annulus, their 2-degree bin and their sector set (0, 1 or -1 = guard)."""

    def __init__(self, shape, cy, cx, r0, w, valid):
        yy, xx = np.indices(shape)
        r = np.hypot(yy - cy, xx - cx)
        th = np.mod(np.arctan2(yy - cy, xx - cx), 2 * np.pi)
        sel = (np.abs(r - r0) <= w) & valid
        self.idx = np.flatnonzero(sel)
        self.bin = (th.ravel()[self.idx] / (2 * np.pi) * NBIN).astype(int) % NBIN
        self.npix = np.bincount(self.bin, minlength=NBIN).astype(float)
        pos = np.arange(NBIN) % SECTOR
        st = (np.arange(NBIN) // SECTOR) % 2
        st[(pos < GUARD) | (pos >= SECTOR - GUARD)] = -1
        st[self.npix == 0] = -1
        self.set = st
        thb = (np.arange(NBIN) + 0.5) * 2 * np.pi / NBIN
        self.e = np.exp(-2j * thb)

    def c2(self, frames):
        """(n, 2) complex: c2 of each frame from set 0 and from set 1 (bin means, set mean removed)."""
        f = frames.reshape(len(frames), -1)[:, self.idx].astype(np.float64)
        sums = np.zeros((len(frames), NBIN))
        for j in range(NBIN):
            m = self.bin == j
            if m.any():
                sums[:, j] = f[:, m].sum(1)
        means = sums / np.maximum(self.npix, 1)
        out = np.zeros((len(frames), 2), complex)
        for s in (0, 1):
            b = self.set == s
            x = means[:, b] - means[:, b].mean(1, keepdims=True)
            out[:, s] = 2 * (x * self.e[b]).sum(1) / b.sum()
        return out, means[:, self.set >= 0].mean(1)


def scan_power(a, rings, chunk=64):
    """Per-frame arc power Re(c2_0 c2_1*) and ring mean for every ring: dict r -> (power[n], mean[n])."""
    n = a.shape[0]
    res = {r: ([], []) for r in rings}
    for i in range(0, n, chunk):
        fr = np.asarray(a[i : min(i + chunk, n)])
        for r, ring in rings.items():
            c, mu = ring.c2(fr)
            res[r][0].append((c[:, 0] * np.conj(c[:, 1])).real)
            res[r][1].append(mu)
    return {r: (np.concatenate(p), np.concatenate(m)) for r, (p, m) in res.items()}


def amplitude(power):
    """sqrt(mean power) and its jackknife error over N_BLOCKS consecutive blocks."""
    blocks = np.array_split(power, N_BLOCKS)
    tot = np.sqrt(max(power.mean(), 0))
    jk = np.array(
        [np.sqrt(max(np.concatenate(blocks[:j] + blocks[j + 1 :]).mean(), 0)) for j in range(N_BLOCKS)]
    )
    return float(tot), float(np.sqrt((N_BLOCKS - 1) * jk.var()))


def decay(D, A, sA, floor):
    f = (
        (lambda d, A0, Dc, Ainf: A0 * np.exp(-d / Dc) + Ainf)
        if floor
        else (lambda d, A0, Dc: A0 * np.exp(-d / Dc))
    )
    p0 = [A[0] * 1.2, max(D[-1], 1e-3)] + ([A[-1] * 0.5] if floor else [])
    p, C = curve_fit(
        f,
        D,
        A,
        p0=p0,
        sigma=sA,
        absolute_sigma=True,
        maxfev=20000,
        bounds=([0, 1e-3] + ([0] if floor else []), [np.inf, 1e4] + ([np.inf] if floor else [])),
    )
    e = np.sqrt(np.diag(C))
    return dict(A0=float(p[0]), Dc=float(p[1]), Dc_err=float(e[1]), floor=float(p[2]) if floor else 0.0), f, p


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "paths", nargs="+", help="scans in recording order (files, file.h5::dataset, or a quoted glob)"
    )
    ap.add_argument("--key", help="dataset name inside each file (default: the largest 3D/4D dataset)")
    ap.add_argument("--dose", required=True, help="e-/A^2 per scan, or a comma list per scan")
    ap.add_argument(
        "--peak", type=float, action="append", default=[], help="reflection radius in pixels (repeatable)"
    )
    ap.add_argument("--width", type=float, default=3.0)
    ap.add_argument("--centre", type=float, nargs=2, default=None)
    ap.add_argument("--floor", action="store_true")
    ap.add_argument("--profile-only", action="store_true", help="arc strength vs radius for the first scan")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    paths = [p for s in a.paths for p in (sorted(glob.glob(s)) if any(c in s for c in "*?[") else [s])]
    dose = [float(x) for x in a.dose.split(",")]
    dose = dose * len(paths) if len(dose) == 1 else dose
    if len(dose) != len(paths):
        raise SystemExit("--dose has %d values for %d scans" % (len(dose), len(paths)))
    D = np.cumsum(dose) - np.asarray(dose) / 2  # dose accumulated at the middle of each scan
    out = Path(a.out) if a.out else Path(paths[0].split("::")[0]).parent
    out.mkdir(parents=True, exist_ok=True)

    first = open_frames(paths[0], a.key)
    sub = np.asarray(
        first[np.linspace(0, first.shape[0] - 1, min(300, first.shape[0])).astype(int)], dtype=np.float64
    )
    mean = sub.mean(0)
    valid = mean > 0
    cy, cx = a.centre if a.centre else find_centre(mean)
    rmax = int(min(cy, cx, mean.shape[0] - cy, mean.shape[1] - cx)) - 4
    print("centre (%.1f, %.1f)" % (cy, cx))

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    if a.profile_only or not a.peak:
        radii = list(range(10, rmax, 2))
        rings = {r: Ring(mean.shape, cy, cx, r, 1.0, valid) for r in radii}
        P = scan_power(sub, rings)
        amp = np.array([np.sqrt(max(P[r][0].mean(), 0)) for r in radii])
        mu = np.array([P[r][1].mean() for r in radii])
        print("\n r(px)  arc amplitude  ring mean  contrast")
        for r, x, m in zip(radii, amp, mu):
            print("%5d  %10.4f  %9.3f  %7.4f" % (r, x, m, x / m))
        fig, ax = plt.subplots(figsize=(5, 3), dpi=150)
        ax.plot(radii, amp / mu, color="#3b0f70")
        ax.set_xlabel("radius (px)")
        ax.set_ylabel("arc contrast |c2| / ring mean")
        fig.tight_layout()
        fig.savefig(out / "dose_decay_profile.png")
        print("wrote", out / "dose_decay_profile.png", "-- peaks are the --peak radii")
        return

    rings = {r: Ring(mean.shape, cy, cx, r, a.width, valid) for r in a.peak}
    res = dict(
        paths=paths,
        dose_per_scan=dose,
        dose_mid=D.tolist(),
        centre=[cy, cx],
        peaks={str(r): dict(amp=[], amp_err=[], ring_mean=[]) for r in a.peak},
    )
    for i, p in enumerate(paths):
        data = first if i == 0 else open_frames(p, a.key)
        P = scan_power(data, rings)
        for r in a.peak:
            A, sA = amplitude(P[r][0])
            d = res["peaks"][str(r)]
            d["amp"].append(A)
            d["amp_err"].append(sA)
            d["ring_mean"].append(float(P[r][1].mean()))
        print(
            "scan %d  %s  %d frames  " % (i + 1, p, data.shape[0])
            + "  ".join(
                "r%g: %.4f +/- %.4f"
                % (r, res["peaks"][str(r)]["amp"][-1], res["peaks"][str(r)]["amp_err"][-1])
                for r in a.peak
            ),
            flush=True,
        )

    fig, axs = plt.subplots(1, len(a.peak), figsize=(4.2 * len(a.peak), 3.3), dpi=150, squeeze=False)
    print()
    for k, r in enumerate(a.peak):
        d = res["peaks"][str(r)]
        A, sA = np.array(d["amp"]), np.array(d["amp_err"])
        fit, f, p = decay(D, A, sA, a.floor)
        d.update(fit)
        print(
            "r = %g px:  amplitude falls %.0f%% over %d scans;  Dc = %.2f +/- %.2f e/A^2%s"
            % (
                r,
                100 * (1 - A[-1] / A[0]),
                len(A),
                fit["Dc"],
                fit["Dc_err"],
                "  (floor %.3g)" % fit["floor"] if a.floor else "",
            )
        )
        ax = axs[0, k]
        dd = np.linspace(0, D[-1] * 1.05, 200)
        ax.errorbar(D, A / fit["A0"], sA / fit["A0"], fmt="o", color="#b5367a", ms=4, capsize=2)
        ax.plot(dd, f(dd, *p) / fit["A0"], color="#3b0f70")
        ax.set_xlabel("accumulated dose (e$^-$/$\\AA^2$)")
        ax.set_ylabel("arc amplitude / $A_0$")
        ax.set_ylim(0, 1.1)
        ax.set_title(
            "r = %g px:  $D_c$ = %.1f $\\pm$ %.1f e$^-$/$\\AA^2$" % (r, fit["Dc"], fit["Dc_err"]), fontsize=9
        )
    fig.tight_layout()
    fig.savefig(out / "dose_decay.png")
    json.dump(res, open(out / "dose_decay.json", "w"), indent=1)
    print("wrote", out / "dose_decay.json", "and", out / "dose_decay.png")


if __name__ == "__main__":
    main()
