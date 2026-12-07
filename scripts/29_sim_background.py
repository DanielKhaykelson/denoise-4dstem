"""Measured background of scan 1 for the simulation: radial profile, frame-to-frame gain spread and mean pattern.

The patterns are unrolled by bilinear sampling (geometry.to_polar), as when the file used in the paper was made;
the counts-preserving unroll of the denoising pipeline gives a background within 0.2 % of it.

bg(r)      = azimuthal median of the mean polar pattern (counts per pixel, r = 36 to 103 px)
gain_sd    = spread of the total counts per frame, relative to their median
mean_polar = mean polar pattern of the scan
-> sim/background_scan01.npz   (--check: compare with the file on disk and write nothing)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

import h5py

from denoise4dstem.config import dataset, load_paths
from denoise4dstem.geometry import to_polar
from denoise4dstem.noise import DoseFile

OUT = Path(__file__).resolve().parents[1] / "sim" / "background_scan01.npz"
RMIN = 36


def main() -> None:
    ds = dataset("scan01")
    D = DoseFile(load_paths().clean_h5(ds), ds)
    with h5py.File(D.path, "r") as f:
        P = np.stack(
            [to_polar(D.seam.inpaint(D.frame(f, i).astype(float), tuple(D.shift[i])), D.coords) for i in range(D.n)]
        ).astype(np.float32)
    m = P.mean(0)
    bg = np.median(m, 1)
    tot = P.sum((1, 2))
    g = tot / np.median(tot)
    new = dict(
        bg=bg.astype(np.float32),
        r=np.arange(RMIN, RMIN + len(bg)),
        gain_sd=g.std(),
        mean_polar=m.astype(np.float32),
    )
    if "--check" in sys.argv:
        old = np.load(OUT)
        for k, v in new.items():
            d = float(np.max(np.abs(np.asarray(v, float) - old[k].astype(float))))
            print("%-10s max abs difference %.3g  (scale %.3g)" % (k, d, float(np.max(np.abs(old[k])))))
        return
    np.savez(OUT, **new)
    print("wrote", OUT, " bg %.2f to %.2f counts/px, gain sd %.4f" % (bg[0], bg[-1], g.std()))


if __name__ == "__main__":
    main()
