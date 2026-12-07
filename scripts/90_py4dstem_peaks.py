"""py4DSTEM Bragg peak detection (DataCube.find_Bragg_disks) on scan 1, conventional and blind patch, same settings.
Template: a synthetic zero-mean kernel (Gaussian sigma 3 px minus Gaussian sigma 6 px), since there is no vacuum probe
and the reflections are arcs.  Cross-correlation (corrPower 1), sigma_cc 2, 'poly' subpixel, peaks at least 12 px apart,
at most 6 per pattern, kept when above 30% of the brightest peak of that pattern (py4DSTEM's relative threshold; there
is no noise threshold).  Runs in the environment of environment.yml (py4DSTEM 0.14.18).
-> outputs/py4dstem/peaks_{Flattened,Blind_patch}.npz  (rx, ry, qx, qy, intensity per peak)
usage: python scripts/90_py4dstem_peaks.py
"""

from pathlib import Path

import numpy as np
import py4DSTEM

ROOT = Path(__file__).resolve().parents[1] / "outputs" / "py4dstem"


def kernel(shape, s1=3.0, s2=6.0):
    y = np.fft.fftfreq(shape[0]) * shape[0]
    x = np.fft.fftfreq(shape[1]) * shape[1]
    r2 = y[:, None] ** 2 + x[None] ** 2
    g = lambda s: np.exp(-r2 / (2 * s * s)) / (2 * np.pi * s * s)
    return g(s1) - g(s2)


def main() -> None:
    for m in ("Flattened", "Blind_patch"):
        cube = np.load(ROOT / ("scan01_%s.npy" % m))
        dc = py4DSTEM.DataCube(cube)
        bv = dc.find_Bragg_disks(template=kernel(cube.shape[2:]), corrPower=1, sigma_cc=2, subpixel="poly", minAbsoluteIntensity=0,
                                 minRelativeIntensity=0.3, relativeToPeak=0, minPeakSpacing=12, edgeBoundary=4, maxNumPeaks=6)
        rows = []
        for rx in range(cube.shape[0]):
            for ry in range(cube.shape[1]):
                p = bv.raw[rx, ry]
                for qx, qy, it in zip(p.qx, p.qy, p.I):
                    rows.append((rx, ry, qx, qy, it))
        rows = np.array(rows, np.float32)
        np.savez(ROOT / ("peaks_%s.npz" % m), rx=rows[:, 0], ry=rows[:, 1], qx=rows[:, 2], qy=rows[:, 3], intensity=rows[:, 4])
        print(m, "peaks:", len(rows), "per pattern: %.2f" % (len(rows) / (cube.shape[0] * cube.shape[1])), flush=True)


if __name__ == "__main__":
    main()
