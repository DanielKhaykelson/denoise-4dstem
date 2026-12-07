"""Figure 2, the diffraction summary (old figures 2 and 3 joined), one position followed through.
a-d  scan 1: raw counts, standard route, average of the 24 neighbors, blind patch.
e, f the same position in scans 2 and 6, standard route beside blind patch.
The position is the one whose blind-patch (200) arcs are strongest in scan 6 (a best case; figure 3 gives the statistics).
-> outputs/figures/fig2_diffraction            usage: python scripts/fig2_diffraction.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import h5py
import numpy as np

import fig_paper as fp
from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import CAL_SCAN, DOSE_SCANS, dataset, load_paths
from denoise4dstem.filters import masked_gaussian
from denoise4dstem.geometry import Cart
from denoise4dstem.noise import DoseFile
from denoise4dstem.plotting import save

import matplotlib.pyplot as plt  # noqa: E402

H, W, RMAX, SHIFTS = fp.H, fp.W, fp.RMAX, fp.SHIFTS
RED, DARK, PINK = fp.RED, fp.DARK, fp.PINK


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    grid = scan01_index("scan01", ds.W).reshape(H, W)
    X = np.load(paths.out("real_full", "scan01_Flattened.npz"))["X"].astype(np.float32)
    P = np.load(paths.out("real_full", "scan01_Blind_patch.npz"))["X"].astype(np.float32)
    C = Cart(float(ds.rmin), ds.nr, ds.nth, int(min(ds.rmin + ds.nr - 2, 94)))
    cen = C.r.shape[0] / 2
    vis = (~C.out) & (C.r <= RMAX)
    g2, g1 = masked_gaussian(~C.out, 2.0), masked_gaussian(~C.out, 1.0)
    arc = np.load(paths.out("ratio_scan1.npz"))["arc"]
    y, x = fp.survivor(paths, arc)
    i = grid[y, x]
    print("position", (y, x))

    def cart(p, g=None):
        return np.where(vis, C(p) if g is None else g(C(p)), np.nan)

    nb = grid[y - 2 : y + 3, x - 2 : x + 3].ravel()
    mean24 = X[nb[(nb >= 0) & (nb != i)]].mean(0)
    D = DoseFile(paths.clean_h5(ds), ds)
    with h5py.File(D.path, "r") as f:
        raw = D.frame(f, i).astype(np.float32)
    n = raw.shape[0] // 2
    yy, xx = np.mgrid[-n:n, -n:n]
    rr = np.hypot(yy + 0.5, xx + 0.5)

    FW = 7.2
    P1, P2, CH, G = FW / 4, (FW - 0.1) / 4, 0.0, 0.1  # top panel, strip panel, curve block, gap (inches)
    FH = P1 + G + P2 + CH
    fig = plt.figure(figsize=(FW, FH))
    # ---- top row: scan 1
    top = []
    for j in range(4):
        top.append(fig.add_axes([j * P1 / FW, 1 - P1 / FH, (P1 - 0.02) / FW, (P1 - 0.02) / FH]))
    fp.pat(top[0], np.where((rr >= ds.rmin) & (rr <= RMAX), raw, np.nan), n, "nearest")
    fp.pat(top[1], cart(X[i], g2), cen)
    fp.pat(top[2], cart(mean24, g1), cen)
    fp.pat(top[3], cart(P[i]), cen)
    for j, t in enumerate(("raw counts", "standard", "24 neighbors", "blind patch")):
        fp.letter(top[j], "abcd"[j])
        fp.tag(top[j], t, dx=0.11, color=(PINK if j == 3 else "w"))
    inv_nm = 1.0 / CAL_SCAN
    fp.bar(top[0], n + RMAX - 16 - inv_nm, n + RMAX - 6, inv_nm, "1 nm$^{-1}$")
    fp.tag(top[0], "scan 1", loc="bl", fs=9)
    a = float(arc[y, x])
    fp.point(top[3], cen, ds.r200, a, "(200)", gap=10, length=14)
    fp.point(top[3], cen, ds.r110, a + 180, "(110)", gap=11, length=16, inside=True)
    # ---- strip: the same position, blind patch, scans 2-6
    root = Path(paths.out("py4dstem", "mask.npy")).parent / "series"
    y1 = 1 - (P1 + G + P2) / FH
    for q, k in enumerate((1, 5)):  # scans 2 and 6, standard beside blind patch
        for r, m in enumerate(("Flattened", "Blind_patch")):
            cube = np.load(root / ("%s_%s.npy" % (DOSE_SCANS[k], m)), mmap_mode="r")
            im = np.array(cube[y + SHIFTS[k][0], x + SHIFTS[k][1]], np.float32)
            j = 2 * q + r
            ax = fig.add_axes([(j * P2 + q * 0.1) / FW, y1, (P2 - 0.02) / FW, (P2 - 0.02) / FH])
            fp.pat(ax, np.where(vis, g2(im) if r == 0 else im, np.nan), cen)
            fp.tag(ax, ("standard", "blind patch")[r], dx=0.11 if r == 0 else 0.0, color=("w", PINK)[r])
            if r == 0:
                fp.letter(ax, "ef"[q])
                fp.tag(ax, "scan %d" % (k + 1), loc="bl", fs=9)
    # the peak-finding curve (old panel g) is now in figure 3 (scripts/fig3_peakmaps.py)
    save(fig, paths.out("figures", "fig2_diffraction"))


if __name__ == "__main__":
    main()
