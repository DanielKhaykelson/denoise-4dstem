"""Three ways of cutting a layered cell wall, and what each predicts for the map (preview, not yet in the SI).

Two layers with helix angles a1 and a2 to the cell axis and opposite sense (the values of outputs/layer_share.json).
A microfibril at the helix angle a, at a place where the wall has the tangent t and the cell axis is z, runs along
cos(a) z + sin(a) t.  What the beam sees is the part of this vector at right angles to the beam:
  transverse cut (beam along z)             sin(a) t        both layers along the wall, parallel to the boundary
  longitudinal cut through the centre       cos(a) z        both layers along the cell axis, parallel to the boundary
     (beam along t)
  longitudinal cut along the side           both parts      the layers at +a1 and -a2 to the boundary
     (beam along the wall normal)
In the first two cuts the interface between the layers is parallel to the beam: a sharp boundary without a band in
which both layers are in the beam.  The third cut is drawn with the measured angles and band, so it shows the data.
-> outputs/figures/figS_cut_options          usage: python scripts/figS_cut_options.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from matplotlib.patches import Ellipse, Polygon, Rectangle

import fig_paper as fp
from denoise4dstem.config import STEP_SCAN_NM, load_paths
from denoise4dstem.plotting import orient_rgb, save

import matplotlib.pyplot as plt  # noqa: E402

H, W = fp.H, fp.W


def light(c, f):
    return c + (1 - c) * f


def field(ax, cu, cl, slope, row_b, band, ang_up, ang_lo, len_up=1.0, len_lo=1.0):
    """the scanned area (W x H positions): upper layer above the boundary, lower layer below; angles in degrees below
    the fast scan axis, stick length = the share of the microfibril that lies in the plane of the section."""
    xs = np.array([-0.5, W - 0.5])
    yb = row_b + np.tan(np.deg2rad(slope)) * (xs - W / 2)
    hb = 0.5 * band / np.cos(np.deg2rad(slope))
    up = Polygon([[xs[0], -0.5], [xs[1], -0.5], [xs[1], yb[1] - hb], [xs[0], yb[0] - hb]], closed=True, fc=light(cu, 0.6), ec="none")
    lo = Polygon([[xs[0], yb[0] + hb], [xs[1], yb[1] + hb], [xs[1], H - 0.5], [xs[0], H - 0.5]], closed=True, fc=light(cl, 0.6), ec="none")
    ax.add_patch(up)
    ax.add_patch(lo)
    clips = [(up, ((cu, ang_up, len_up),)), (lo, ((cl, ang_lo, len_lo),))]
    if band > 0:
        mid = Polygon([[xs[0], yb[0] - hb], [xs[1], yb[1] - hb], [xs[1], yb[1] + hb], [xs[0], yb[0] + hb]], closed=True, fc=light(0.5 * (cu + cl), 0.6), ec="none")
        ax.add_patch(mid)
        clips.append((mid, ((cu, ang_up, len_up), (cl, ang_lo, len_lo))))
        for s in (-1, 1):
            ax.plot(xs, yb + s * hb, color="k", lw=0.7, ls=(0, (4, 3)))
    else:
        ax.plot(xs, yb, color="k", lw=1.2)
    yy, xx = np.mgrid[2:H:4, 2:W:4]
    for pat, sets in clips:
        for c, ang, ln in sets:
            t = np.deg2rad(ang)
            dx, dy = 1.7 * ln * np.cos(t), 1.7 * ln * np.sin(t)
            for x, y in zip(xx.ravel(), yy.ravel()):
                (l,) = ax.plot([x - dx, x + dx], [y - dy, y + dy], color=c * 0.6, lw=1.3, solid_capstyle="round")
                l.set_clip_path(pat)
                if ln < 0.2:
                    (l,) = ax.plot([x], [y], "o", color=c * 0.6, ms=2.2)
                    l.set_clip_path(pat)
    ax.add_patch(Rectangle((-0.5, -0.5), W, H, fill=False, ec="k", lw=2.0))
    ax.set_xlim(-0.5, W - 0.5)
    ax.set_ylim(H - 0.5, -0.5)
    ax.set_aspect("equal")
    ax.axis("off")


def icon(ax, kind, cu, cl):
    """a tube (cell axis horizontal) and the plane of the cut."""
    ax.set_xlim(-0.6, 4.6)
    ax.set_ylim(-1.5, 1.5)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.add_patch(Rectangle((0.3, -1), 3.4, 2, fc=light(cu, 0.55), ec="none"))
    ax.plot([0.3, 3.7], [1, 1], color="k", lw=0.8)
    ax.plot([0.3, 3.7], [-1, -1], color="k", lw=0.8)
    ax.add_patch(Ellipse((3.7, 0), 0.7, 2, fc=light(cu, 0.55), ec="k", lw=0.8))
    ax.add_patch(Ellipse((0.3, 0), 0.7, 2, fc=light(cu, 0.3), ec="k", lw=0.8))
    ax.add_patch(Ellipse((0.3, 0), 0.52, 1.5, fc=light(cl, 0.3), ec="k", lw=0.6))
    ax.add_patch(Ellipse((0.3, 0), 0.33, 0.95, fc="w", ec="k", lw=0.6))
    red = "#c0392b"
    if kind == 0:  # transverse: a disc across the tube
        ax.add_patch(Ellipse((2.2, 0), 0.85, 2.5, fc=red, ec="k", lw=0.8, alpha=0.75, zorder=5))
    elif kind == 1:  # through the centre, seen edge-on from the front: a plane containing the axis and the viewer
        ax.add_patch(Polygon([[1.0, -0.12], [3.3, -0.12], [3.3, 0.12], [1.0, 0.12]], closed=True, fc=red, ec="k", lw=0.8, alpha=0.85, zorder=5))
        ax.plot([-0.5, 4.5], [0, 0], color="k", lw=0.6, ls=(0, (2, 2)), zorder=4)
    else:  # along the side: a slab on the front of the tube
        ax.add_patch(Polygon([[1.0, -0.62], [3.3, -0.62], [3.3, 0.62], [1.0, 0.62]], closed=True, fc=red, ec="k", lw=0.8, alpha=0.75, zorder=5))


def main() -> None:
    paths = load_paths()
    S = json.load(open(paths.out("layer_share.json")))
    I = np.load(paths.out("direction_interface.npz"))
    slope = S["boundary_direction_deg"]
    row_b = float(np.nanmedian(I["scan01|Blind_patch|y0"])) + S["scan01|standard"]["ramp_centre_positions"]
    band = S["scan01|standard"]["ramp_width_nm"] / STEP_SCAN_NM
    f_up, f_lo = S["upper layer"]["fibril_direction_in_map_deg"], S["lower layer"]["fibril_direction_in_map_deg"]
    a1, a2 = abs(S["upper layer"]["angle_to_boundary_deg"]), abs(S["lower layer"]["angle_to_boundary_deg"])
    cu = orient_rgb(np.array([(154 + 90) % 180]))[0, :3]
    cl = orient_rgb(np.array([(54 + 90) % 180]))[0, :3]
    s1, c1, s2, c2 = np.sin(np.deg2rad(a1)), np.cos(np.deg2rad(a1)), np.sin(np.deg2rad(a2)), np.cos(np.deg2rad(a2))
    cases = (
        ("transverse cut", "both along the wall;" + chr(10) + "sharp boundary", dict(band=0, ang_up=slope, ang_lo=slope, len_up=s1, len_lo=s2)),
        ("through the centre", "both along the cell axis;" + chr(10) + "sharp boundary", dict(band=0, ang_up=slope, ang_lo=slope, len_up=c1, len_lo=c2)),
        ("along the side", "two directions that cross, and a band" + chr(10) + "with both layers: as measured", dict(band=band, ang_up=slope + a1, ang_lo=slope - a2)),
    )
    FW = 7.2
    PW = (FW - 0.25) / 3
    PH = PW * H / W
    FH = PH + 1.55
    fig = plt.figure(figsize=(FW, FH))
    for k, (title, note, kw) in enumerate(cases):
        x = (0.05 + k * (PW + 0.07)) / FW
        ax = fig.add_axes([x, 0.42 / FH, PW / FW, PH / FH])
        field(ax, cu, cl, slope, row_b, **kw)
        fig.text(x + PW / FW / 2, (0.36) / FH, note, fontsize=8, ha="center", va="top", linespacing=1.15)
        fig.text(x + 0.02 / FW, (FH - 0.03) / FH, "abc"[k], fontsize=12, fontweight="bold", ha="left", va="top")
        fig.text(x + PW / FW / 2 + 0.1 / FW, (FH - 0.06) / FH, title, fontsize=9, fontweight="bold", ha="center", va="top", color="k")
        axi = fig.add_axes([x + 0.45 / FW, (PH + 0.47) / FH, (PW - 0.9) / FW, 0.78 / FH])
        icon(axi, k, cu, cl)
    save(fig, paths.out("figures", "figS_cut_options"))


if __name__ == "__main__":
    main()
