"""SI figure: the second exposure records a changed specimen.

One position in two consecutive scans.  Top: Noise2Noise trained between two scans (the pattern of each scan predicts
the next scan at the same position).  Bottom: blind patch, each scan on its own.  One colour scale per row.
Also the arc strength of the lower layer in scan 2 relative to scan 1 (standard patterns averaged), for the caption.
-> outputs/figures/figS_scan_to_scan, outputs/scan_to_scan.json          usage: python scripts/figS_scan_to_scan.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np

import fig_paper as fp
from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import DOSE_SCANS, dataset, load_paths
from denoise4dstem.geometry import Cart
from denoise4dstem.plotting import save

import matplotlib.pyplot as plt  # noqa: E402

H, W, SHIFTS, RMAX = fp.H, fp.W, fp.SHIFTS, fp.RMAX
POS = (43, 37)  # scan row, column on the scan-1 raster (the position of the table-of-contents graphic)
ROWS = (("N2N_scan-to-scan_big", "Noise2Noise, two exposures", "#ffd28a"), ("Blind_patch", "blind patch", fp.PINK))


def moved(a, k, fill=-1):
    sy, sx = SHIFTS[k]
    out = np.full((H, W), fill, dtype=a.dtype)
    ya, yb = slice(max(0, -sy), min(H, H - sy)), slice(max(0, sy), min(H, H + sy))
    xa, xb = slice(max(0, -sx), min(W, W - sx)), slice(max(0, sx), min(W, W + sx))
    out[ya, xa] = a[yb, xb]
    return out


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    C = Cart(float(ds.rmin), ds.nr, ds.nth, int(min(ds.rmin + ds.nr - 2, 94)))
    cen = C.r.shape[0] / 2
    vis = (~C.out) & (C.r <= RMAX)
    grids = [moved(scan01_index(s, dataset(s).W).reshape(H, W), k) for k, s in enumerate(DOSE_SCANS[:2])]

    # arc strength of the lower layer, scan 2 relative to scan 1: arc window (+-20 deg) minus the window 90 deg away
    reg = np.zeros((H, W), bool)
    reg[18:, 3:-3] = True
    reg &= np.all([g >= 0 for g in grids], 0)
    mean = [np.load(paths.out("real_full", "%s_Flattened.npz" % s))["X"][grids[k][reg]].astype(np.float32).mean(0) for k, s in enumerate(DOSE_SCANS[:2])]
    nth = mean[0].shape[1]
    fold = lambda p: 0.5 * (p[:, : nth // 2] + p[:, nth // 2 :])
    k200, k110 = int(round(ds.r200 - ds.rmin)), int(round(ds.r110 - ds.rmin))
    d = np.abs((np.arange(nth // 2) - np.argmax(fold(mean[0])[k200 - 3 : k200 + 4].mean(0)) + nth // 4) % (nth // 2) - nth // 4) * 360.0 / nth
    arc = lambda p, k: float((fold(p)[k - 4 : k + 5][:, d <= 20].mean() - fold(p)[k - 4 : k + 5][:, d >= 70].mean()))
    res = {"positions": int(reg.sum()), "scan2_over_scan1_110": arc(mean[1], k110) / arc(mean[0], k110), "scan2_over_scan1_200": arc(mean[1], k200) / arc(mean[0], k200)}
    print(res)
    json.dump(res, open(paths.out("scan_to_scan.json"), "w"), indent=1)

    PW = 2.3
    fig = plt.figure(figsize=(2 * PW, 2 * PW))
    cm = plt.get_cmap("magma").copy()
    cm.set_bad("k")
    for i, (m, name, col) in enumerate(ROWS):
        pats = [np.where(vis, C(np.load(paths.out("real_full", "%s_%s.npz" % (s, m)))["X"][grids[k][POS]].astype(np.float32)), np.nan) for k, s in enumerate(DOSE_SCANS[:2])]
        fin = pats[0][np.isfinite(pats[0])]
        lo, hi = np.percentile(fin, 1), np.percentile(fin, 99.7)
        for k, v in enumerate(pats):
            ax = fig.add_axes([k / 2, 1 - (i + 1) / 2, (PW - 0.03) / (2 * PW), (PW - 0.03) / (2 * PW)])
            ax.imshow(v, cmap=cm, vmin=lo, vmax=hi, interpolation="bilinear")
            ax.set_xlim(cen - RMAX - 2, cen + RMAX + 2)
            ax.set_ylim(cen + RMAX + 2, cen - RMAX - 2)
            fp.clean(ax)
            if i == 0:
                fp.tag(ax, "scan %d" % (k + 1), "tr")
            if k == 0:
                fp.tag(ax, name, "bl", color=col)
                fp.letter(ax, "ab"[i])
            if i == 1 and k == 1:
                fp.bar(ax, cen + RMAX - 14 - 1.0 / fp.CAL_SCAN, cen + RMAX - 6, 1.0 / fp.CAL_SCAN, "1 nm$^{-1}$")
    save(fig, paths.out("figures", "figS_scan_to_scan"))


if __name__ == "__main__":
    main()
