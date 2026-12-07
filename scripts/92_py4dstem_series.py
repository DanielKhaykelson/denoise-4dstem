"""Standard py4DSTEM peak detection over the dose series, scans 1-6, conventional / binomial N2N / blind patch.
Two stages, both in the environment of environment.yml:
  python scripts/92_py4dstem_series.py export     -> outputs/py4dstem/series/<scan>_<method>.npy
  python scripts/92_py4dstem_series.py detect     -> outputs/py4dstem/series/peaks_<scan>_<method>.npz
Detection settings as in 90_py4dstem_peaks.py (find_Bragg_disks, synthetic zero-mean blob template, peaks above 30% of
the brightest, at least 12 px apart, at most 6 per pattern).
"""

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "py4dstem" / "series"
METH = ("Flattened", "N2N_binomial_big", "N2N_scan-to-scan_big", "Blind_patch")  # the three networks are the same size
H, W = 50, 48


def export() -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from denoise4dstem.benchmark import scan01_index
    from denoise4dstem.config import DOSE_SCANS, dataset, load_paths
    from denoise4dstem.geometry import Cart

    paths = load_paths()
    OUT.mkdir(parents=True, exist_ok=True)
    ds0 = dataset("scan01")
    C = Cart(float(ds0.rmin), ds0.nr, ds0.nth, int(min(ds0.rmin + ds0.nr - 2, 94)))
    for s in DOSE_SCANS:
        idx = scan01_index(s, dataset(s).W)
        np.save(OUT / ("%s_valid.npy" % s), (idx >= 0).reshape(H, W))
        for m in METH:
            if (OUT / ("%s_%s.npy" % (s, m))).exists():
                continue
            X = np.load(paths.out("real_full", "%s_%s.npz" % (s, m)))["X"].astype(np.float32)
            cube = np.zeros((H * W,) + C.r.shape, np.float16)
            for p in np.flatnonzero(idx >= 0):
                im = np.nan_to_num(C(X[idx[p]]))
                im[C.out] = np.median(im[~C.out])
                cube[p] = im
            np.save(OUT / ("%s_%s.npy" % (s, m)), cube.reshape(H, W, *C.r.shape))
            print(s, m, flush=True)


def detect() -> None:
    import py4DSTEM

    def kernel(shape, s1=3.0, s2=6.0):
        y, x = np.fft.fftfreq(shape[0]) * shape[0], np.fft.fftfreq(shape[1]) * shape[1]
        r2 = y[:, None] ** 2 + x[None] ** 2
        g = lambda s: np.exp(-r2 / (2 * s * s)) / (2 * np.pi * s * s)
        return g(s1) - g(s2)

    for f in sorted(OUT.glob("scan*_*.npy")):
        if f.stem.endswith("_valid") or (OUT / ("peaks_%s.npz" % f.stem)).exists():
            continue
        cube = np.load(f).astype(np.float32)
        bv = py4DSTEM.DataCube(cube).find_Bragg_disks(template=kernel(cube.shape[2:]), corrPower=1, sigma_cc=2, subpixel="poly", minAbsoluteIntensity=0,
                                                      minRelativeIntensity=0.3, relativeToPeak=0, minPeakSpacing=12, edgeBoundary=4, maxNumPeaks=6)
        rows = [(rx, ry, qx, qy, it) for rx in range(H) for ry in range(W) for qx, qy, it in zip(bv.raw[rx, ry].qx, bv.raw[rx, ry].qy, bv.raw[rx, ry].I)]
        rows = np.array(rows, np.float32)
        np.savez(OUT / ("peaks_%s.npz" % f.stem), rx=rows[:, 0], ry=rows[:, 1], qx=rows[:, 2], qy=rows[:, 3], intensity=rows[:, 4])
        print(f.stem, len(rows), flush=True)


if __name__ == "__main__":
    {"export": export, "detect": detect}[sys.argv[1]]()
