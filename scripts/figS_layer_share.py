"""How the (200) intensities of the two wall layers change across the boundary between them (scans 1 and 2).

For every position the (200) arc intensity of each layer is the +-12 deg window on the arc azimuth of that layer minus
the mean of the two windows midway between the layers (as in 84_direction_and_interface.py).  The positions are sorted
by their distance from the boundary (boundary row of every scan column from the blind-patch patterns of scan 1,
smoothed along the columns), and each intensity is divided by its mean far inside its own layer.
If the layers meet at an interface that is inclined to the section, the intensity of each layer follows the thickness
it fills: a straight ramp across the band.  The ramp is fitted to the standard patterns; its width and the section
thickness give the inclination of the interface.
Also: the direction of the boundary in the map and the angle of the microfibrils of each layer to it.
-> outputs/figures/figS_layer_share, outputs/layer_share.json       usage: python scripts/figS_layer_share.py
"""

import importlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from scipy.ndimage import median_filter
from scipy.optimize import curve_fit

import fig_paper as fp
from denoise4dstem.config import STEP_SCAN_NM, dataset, load_paths
from denoise4dstem.plotting import orient_rgb, save

import matplotlib.pyplot as plt  # noqa: E402

m84 = importlib.import_module("84_direction_and_interface")
H, W, TOP, BULK = m84.H, m84.W, m84.TOP, m84.BULK
THICK_NM = 200.0  # section thickness
EDGES = np.arange(-9.5, 17.5, 1.0)  # distance bins, scan positions (negative = upper layer)


def ramp(d, d0, width):
    """share of the thickness filled by the lower layer at distance d: 0 -> 1 over ``width``, centred on d0."""
    return np.clip(0.5 + (d - d0) / width, 0.0, 1.0)


def logistic(d, d0, w):
    return 1.0 / (1.0 + np.exp(-(d - d0) / w))


def profile(v, d, ok):
    idx = np.digitize(d, EDGES) - 1
    mean, sem = np.full(len(EDGES) - 1, np.nan), np.full(len(EDGES) - 1, np.nan)
    for k in range(len(EDGES) - 1):
        q = v[(idx == k) & ok & np.isfinite(v)]
        if len(q) >= 8:
            mean[k], sem[k] = q.mean(), q.std() / np.sqrt(len(q))
    return mean, sem


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    k200 = int(round(ds.r200 - ds.rmin))
    I = np.load(paths.out("direction_interface.npz"))
    y0 = I["scan01|Blind_patch|y0"]
    cols = np.arange(W)
    fin = np.isfinite(y0)
    y0s = median_filter(np.interp(cols, cols[fin], y0[fin]), 7, mode="nearest")
    fit = np.polyfit(cols[fin], y0[fin], 1)
    slope = float(np.degrees(np.arctan(fit[0])))  # boundary direction in the map, deg below the fast scan axis
    yy, xx = np.mgrid[:H, :W]
    d = ((yy - y0s[xx]) * np.cos(np.deg2rad(slope))).ravel()
    ok = np.ones(H * W, bool)
    ok[23 * W + 24] = False  # the one position with a damaged pattern

    cen = 0.5 * (EDGES[:-1] + EDGES[1:])
    out = {"boundary_direction_deg": slope, "section_thickness_nm": THICK_NM}
    prof = {}
    for s, sh in (("scan01", (0, 0)), ("scan02", (0, -1))):
        for m, lab in (("Flattened", "standard"), ("Blind_patch", "blind patch")):
            p = m84.folded(m84.on_raster(paths, s, m, sh), k200)
            b0, b1 = m84.win(p, (TOP + BULK) / 2, 12), m84.win(p, (TOP + BULK) / 2 + 90, 12)
            up, lo = m84.win(p, TOP, 12) - 0.5 * (b0 + b1), m84.win(p, BULK, 12) - 0.5 * (b0 + b1)
            up = up / np.nanmean(up[(d < -5) & ok])
            lo = lo / np.nanmean(lo[(d > 11) & ok])
            pu, eu = profile(up, d, ok)
            pl, el = profile(lo, d, ok)
            prof[(s, lab)] = (pu, eu, pl, el)
            f = np.isfinite(pu) & np.isfinite(pl)
            x = np.r_[cen[f], cen[f]]
            y = np.r_[1 - pu[f], pl[f]]  # both follow the share of the lower layer
            e = np.r_[eu[f], el[f]]
            qr, _ = curve_fit(ramp, x, y, p0=(0.0, 8.0), sigma=e, bounds=((-6, 1), (8, 30)))
            ql, _ = curve_fit(logistic, x, y, p0=(0.0, 2.0), sigma=e)
            chi = lambda fn, q: float(np.sum(((fn(x, *q) - y) / e) ** 2) / (len(x) - 2))
            width_nm = float(qr[1] * STEP_SCAN_NM)
            out["%s|%s" % (s, lab)] = {
                "ramp_centre_positions": float(qr[0]),
                "ramp_width_nm": width_nm,
                "inclination_to_section_plane_deg": float(np.degrees(np.arctan(THICK_NM / width_nm))),
                "reduced_chi2_ramp": chi(ramp, qr),
                "reduced_chi2_logistic": chi(logistic, ql),
                "logistic_1090_width_nm": float(4.39 * ql[1] * STEP_SCAN_NM),
                "sum_of_the_two_normalised_intensities_in_the_band": float(np.nanmean((pu + pl)[np.abs(cen - qr[0]) < qr[1] / 2])),
                "upper": [None if not np.isfinite(v) else round(float(v), 3) for v in pu],
                "lower": [None if not np.isfinite(v) else round(float(v), 3) for v in pl],
            }
            prof[(s, lab, "fit")] = qr
    out["distance_positions"] = cen.tolist()

    # microfibril direction of each layer against the boundary (map axes; the scan rotation is not calibrated)
    bp = np.load(paths.out("real_maps.npz"))["scan01|Blind patch|az"].astype(float)
    upm = fp.dd(bp, TOP) < fp.dd(bp, BULK)
    cmean = lambda a: float(np.degrees(np.angle(np.nanmean(np.exp(2j * np.deg2rad(a)))) / 2) % 180)
    for name, sel in (("upper", upm), ("lower", ~upm)):
        t = cmean(bp[sel])  # arc azimuth; fibril along (column, row) = (cos t, -sin t)
        fib = float(np.degrees(np.arctan2(-np.sin(np.deg2rad(t)), np.cos(np.deg2rad(t)))) % 180)  # deg below the fast axis
        a = (fib - slope + 90) % 180 - 90
        out["%s layer" % name] = {"arc_azimuth_deg": t, "fibril_direction_in_map_deg": fib, "angle_to_boundary_deg": float(a)}
    json.dump(out, open(paths.out("layer_share.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "distance_positions"}, indent=1))

    # ---- figure: the map of the share, and the two intensities against the distance from the boundary
    cu, cl = orient_rgb(np.array([(TOP + 90) % 180]))[0, :3] * 0.75, orient_rgb(np.array([(BULK + 90) % 180]))[0, :3] * 0.8
    PW = 3.0
    fig = plt.figure(figsize=(7.2, PW * H / W))
    axm = fig.add_axes([0, 0, PW / 7.2, 1])
    sh = I["scan01|Blind_patch|share"]
    im = axm.imshow(np.where(np.isfinite(sh), sh, 0.0), cmap="magma", vmin=0, vmax=1, interpolation="nearest")
    for off in (-0.5, 0.5):
        q = prof[("scan01", "standard", "fit")]
        axm.plot(cols, y0s + (q[0] + off * q[1]) / np.cos(np.deg2rad(slope)), color="w", lw=1.3, ls=(0, (4, 3)))
    fp.clean(axm)
    axm.set_xlim(-0.5, W - 0.5)
    axm.set_ylim(H - 0.5, -0.5)
    axm.text(0.03, 0.97, "a", transform=axm.transAxes, fontsize=13, fontweight="bold", ha="left", va="top", bbox=fp.WBOX)
    L = 500 / STEP_SCAN_NM
    axm.plot([2.4, 2.4 + L], [H - 3, H - 3], color="w", lw=3, solid_capstyle="butt")
    axm.text(2.4 + L / 2, H - 3.6, "500 nm", color="w", fontsize=8.5, fontweight="bold", ha="center", va="bottom")
    cax = axm.inset_axes([0.42, 0.06, 0.5, 0.03])
    cb = fig.colorbar(im, cax=cax, orientation="horizontal")
    cb.set_ticks([0, 0.5, 1])
    cb.outline.set_edgecolor("w")
    cax.tick_params(colors="w", labelsize=8, length=2)
    cax.set_title("share of the upper layer", color="w", fontsize=8.5, fontweight="bold", pad=3)

    ax = fig.add_axes([(PW + 0.75) / 7.2, 0.155, (7.2 - PW - 0.85) / 7.2, 0.80])
    xnm = cen * STEP_SCAN_NM
    q = prof[("scan01", "standard", "fit")]
    xs = np.linspace(EDGES[0], EDGES[-1], 400)
    ax.plot(xs * STEP_SCAN_NM, 1 - ramp(xs, *q), color=cu, lw=1.4, ls=(0, (4, 3)))
    ax.plot(xs * STEP_SCAN_NM, ramp(xs, *q), color=cl, lw=1.4, ls=(0, (4, 3)))
    for j, c in ((0, cu), (2, cl)):
        pb = prof[("scan01", "blind patch")]
        ax.plot(xnm, pb[j], color=c, lw=2.2)
        ps = prof[("scan01", "standard")]
        ax.errorbar(xnm, ps[j], ps[j + 1], color=c, marker="o", ms=4.5, lw=0, elinewidth=1.0, mfc="w", mew=1.3)
    ax.axhline(0, color="0.6", lw=0.7, zorder=0)
    ax.set_xlim(EDGES[0] * STEP_SCAN_NM, EDGES[-1] * STEP_SCAN_NM)
    ax.set_ylim(-0.12, 1.3)
    ax.set_yticks([0, 0.5, 1])
    ax.set_xlabel("distance from the boundary [nm]")
    ax.set_ylabel("(200) intensity of the layer" + chr(10) + "(1 = inside the layer)")
    ax.text(0.03, 0.97, "upper layer", transform=ax.transAxes, color=cu, fontsize=9.5, fontweight="bold", ha="left", va="top")
    ax.text(0.97, 0.97, "lower layer", transform=ax.transAxes, color=cl, fontsize=9.5, fontweight="bold", ha="right", va="top")
    ax.text(0.97, 0.45, "circles: standard" + chr(10) + "lines: blind patch" + chr(10) + "dashed: inclined interface", transform=ax.transAxes, fontsize=8, ha="right", va="center", linespacing=1.25)
    ax.text(-0.2, 1.0, "b", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="right", va="center")
    save(fig, paths.out("figures", "figS_layer_share"))


if __name__ == "__main__":
    main()
