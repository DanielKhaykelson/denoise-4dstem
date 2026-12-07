"""Write the toy dataset data/toy_cellulose_sim.h5: a small simulated scan of plant-cell-wall cellulose on a
charge-sharing detector, for trying the notebooks and the viewer without real data.

What it is: a 32 x 32 crop of the simulated specimen of the paper (sim.specimen: orientation domains, crossings,
amorphous gaps; patterns from the multislice library), at the dose of scan 1 (dose 1), recorded by the
charge-sharing detector fitted to scan 1 (QS = 0.5, QD = 0.3; scripts/41_charge_sharing.py).  A direct beam is
added inside the radial range the methods use (r < 36 px), so the centre can be found as on real data.

Contents:
    data          (32, 32, 240, 240) uint16 counts, Cartesian frames (direct beam at pixel (120, 120))
    truth/alpha   (32, 32, 2) arc azimuth of the one or two cellulose populations at each position (deg; NaN = none)
    truth/amp     (32, 32, 2) their arc strength (0 = none)
    truth/crystalline (32, 32) bool

usage: python scripts/make_toy_data.py
"""

import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5py
import numpy as np

from denoise4dstem import sim

QS, QD = 0.5, 0.3
ROWS, COLS = slice(14, 46), slice(8, 40)  # 32 x 32 positions of the 60 x 48 specimen
OUT = ROOT / "data" / "toy_cellulose_sim.h5"


def main() -> None:
    """Simulate the crop and write it with its ground truth."""
    cs_counts = importlib.import_module("43_cs_fit").cs_counts
    kappa = json.load(open(ROOT / "outputs" / "sim" / "full_cs" / "setup.json"))["kappa"]
    sp, L = sim.specimen(), sim.load_library()
    grid = np.arange(sim.H * sim.W).reshape(sim.H, sim.W)[ROWS, COLS]
    yy, xx = np.mgrid[: sim.S, : sim.S] - sim.C0
    beam = 300.0 * np.exp(-(yy**2 + xx**2) / (2 * 3.0**2))
    bg = sim.background_cart() + beam
    rng = np.random.default_rng(0)
    data = np.empty(grid.shape + (sim.S, sim.S), np.uint16)
    for (r, c), i in np.ndenumerate(grid):
        lam = sp.gain[i] * (bg + kappa * sim.signal(sp, L, i))
        data[r, c] = cs_counts(rng, lam, QS, QD)
    OUT.parent.mkdir(exist_ok=True)
    with h5py.File(OUT, "w") as f:
        d = f.create_dataset("data", data=data, compression="gzip", compression_opts=9, chunks=(1, 1, 240, 240))
        d.attrs.update(
            description="Simulated cellulose 4D-STEM scan on a charge-sharing detector (toy data, denoise-4dstem)",
            centre="(120, 120)",
            rmin=36,
            rmax=103,
            charge_sharing="QS=%.1f QD=%.1f" % (QS, QD),
        )
        f["truth/alpha"] = sp.alpha[grid]
        f["truth/amp"] = sp.amp[grid]
        f["truth/crystalline"] = sp.present[grid]
    print("%s  %.1f MB  mean counts/frame %.0f" % (OUT, OUT.stat().st_size / 1e6, data.sum((2, 3)).mean()))


if __name__ == "__main__":
    main()
