"""How a tangential section through a layered cell wall gives the measured map (schematic, for the SI).

Measured (outputs/layer_share.json): section thickness 200 nm (nominal), band in which both layers are in the beam
about 600 nm wide, hence an interface at about 18 deg to the section plane; microfibrils at 18 and 62 deg to the
boundary, on opposite sides of it.  A plane that cuts a cylinder of radius r at the distance h from its axis meets
the surface at the angle arccos(h / r), so the section lies at h = 0.95 r of the interface between the two layers.
The scanned area holds one boundary only; if the lower layer is the inner one, this needs r of about 5 um or more.
Assumed, not measured: the radius of the cell (drawn for r = 7 um), which of the two layers is the outer one, the
sense of the two helices, and that the boundary runs along the cell axis.
a  the cell wall as two layers of helically wound microfibrils, with the section cut from its side
b  the cut seen along the cell axis; inset: the interface inside the section, to scale
c  the section as the beam sees it, with the scanned area of Figure 4a
-> outputs/figures/figS_section_geometry          usage: python scripts/figS_section_geometry.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from matplotlib.patches import Polygon, Rectangle

import fig_paper as fp
from denoise4dstem.config import STEP_SCAN_NM, load_paths
from denoise4dstem.plotting import orient_rgb, save

import matplotlib.pyplot as plt  # noqa: E402

R_IF, R_OUT, R_LUM = 7.0, 7.7, 5.0  # um: interface, outer surface, lumen (assumed)
PSI = np.deg2rad(24.0)  # panel a: the tube is turned by this angle about the vertical
H, W = fp.H, fp.W


def light(c, f):
    return c + (1 - c) * f


def scr(X, Y, Z):
    """tube coordinates (X along the axis, Y up, Z towards the viewer) -> drawing plane of panel a."""
    return np.asarray(X) * np.cos(PSI) + np.asarray(Z) * np.sin(PSI), np.asarray(Y)


def body(ax, x0, x1, rho, c, alpha_deg, sense, zorder):
    """visible half of a cylinder between x0 and x1 with its helical microfibrils; returns the patch."""
    yy = np.linspace(rho, -rho, 60)
    zf = np.sqrt(np.clip(rho**2 - yy**2, 0, None))
    right = np.c_[scr(x1, yy, zf)]
    left = np.c_[scr(x0, yy[::-1], zf[::-1])]
    pat = Polygon(np.r_[right, left], closed=True, fc=light(c, 0.55), ec="k", lw=0.8, zorder=zorder)
    ax.add_patch(pat)
    phi = np.linspace(0, np.pi, 80)
    pitch = rho / np.tan(np.deg2rad(alpha_deg))
    for X0 in np.arange(x0 - 4 * pitch, x1 + 4 * pitch, 0.42 / np.sin(np.deg2rad(alpha_deg))):
        X = X0 + sense * pitch * (phi - np.pi / 2)
        (ln,) = ax.plot(*scr(X, rho * np.cos(phi), rho * np.sin(phi)), color=c * 0.7, lw=0.8, zorder=zorder + 1)
        ln.set_clip_path(pat)
    return pat


def cap(ax, x0, r_out, r_in, c, zorder):
    """end face at x0: the ring between r_in and r_out."""
    t = np.linspace(0, 2 * np.pi, 120)
    for rho, fc in ((r_out, light(c, 0.25)), (r_in, "w")):
        ax.add_patch(Polygon(np.c_[scr(x0, rho * np.cos(t), rho * np.sin(t))], closed=True, fc=fc, ec="k", lw=0.8, zorder=zorder))


def main() -> None:
    paths = load_paths()
    S = json.load(open(paths.out("layer_share.json")))
    t_um = S["section_thickness_nm"] / 1000
    band = S["scan01|standard"]["ramp_width_nm"] / 1000
    incl = np.degrees(np.arctan(t_um / band))
    a_up, a_lo = abs(S["upper layer"]["angle_to_boundary_deg"]), abs(S["lower layer"]["angle_to_boundary_deg"])
    slope = S["boundary_direction_deg"]
    h = R_IF * np.cos(np.deg2rad(incl))  # distance of the section from the axis
    y2 = np.sqrt(R_IF**2 - h**2)  # the interface at the inner face of the section
    y1 = y2 - band  # ... and at its outer face
    ymax = np.sqrt(R_OUT**2 - h**2)
    cu = orient_rgb(np.array([(fp.dd(0, 0) + 154 + 90) % 180]))[0, :3]  # upper layer of the map (outer, assumed)
    cl = orient_rgb(np.array([(54 + 90) % 180]))[0, :3]  # lower layer of the map (inner, assumed)
    print("h / r = %.3f, inclination %.1f deg, band %.0f nm, angles %.0f and %.0f deg" % (h / R_IF, incl, band * 1000, a_up, a_lo))

    FW, FH = 7.2, 2.55
    fig = plt.figure(figsize=(FW, FH))

    # ---- a: the tube and the section
    ax = fig.add_axes([0.0, 0.0, 3.05 / FW, 1])
    L, XO = 21.0, 5.5
    body(ax, XO, L, R_OUT, cu, a_up, +1, 2)
    cap(ax, XO, R_OUT, R_IF, cu, 4)
    body(ax, 0.0, XO, R_IF, cl, a_lo, -1, 6)
    cap(ax, 0.0, R_IF, R_LUM, cl, 8)
    xa, xb = 10.0, 18.5
    for ylo, yhi, c in ((-ymax, -y2, cu), (-y2, -y1, 0.5 * (cu + cl)), (-y1, y1, cl), (y1, y2, 0.5 * (cu + cl)), (y2, ymax, cu)):
        u, v = scr([xa, xb, xb, xa], [ylo, ylo, yhi, yhi], h)
        ax.add_patch(Polygon(np.c_[u, v], closed=True, fc=light(c, 0.2), ec="none", zorder=12))
    u, v = scr([xa, xb, xb, xa], [-ymax, -ymax, ymax, ymax], h)
    ax.add_patch(Polygon(np.c_[u, v], closed=True, fill=False, ec="k", lw=1.4, zorder=13))
    ax.text(u[1] - 0.2, v[2] + 0.3, "section", fontsize=9, fontweight="bold", ha="right", va="bottom", zorder=14)
    u0, v0 = scr(L, 0, 0)
    ax.annotate("", xy=(u0 + 1.0, R_OUT + 2.2), xytext=(scr(0, 0, 0)[0], R_OUT + 2.2), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2, mutation_scale=10))
    ax.text(0.5 * u0, R_OUT + 2.6, "cell axis", fontsize=8.5, ha="center", va="bottom")
    ax.text(scr(1.6, 0, 0)[0], -R_IF - 0.7, "inner layer", fontsize=8.5, fontweight="bold", color=cl * 0.8, ha="left", va="top")
    ax.text(scr(14.0, 0, 0)[0], -R_OUT - 0.7, "outer layer", fontsize=8.5, fontweight="bold", color=cu * 0.7, ha="center", va="top")
    ax.set_xlim(-3.6, u0 + 4.4)
    ax.set_ylim(-R_OUT - 3.6, R_OUT + 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.02, 0.98, "a", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="top")

    # ---- b: seen along the cell axis (beam from the right); inset: the interface inside the section, to scale
    ax = fig.add_axes([3.1 / FW, 0.0, 2.0 / FW, 1])
    for rho, fc in ((R_OUT, light(cu, 0.35)), (R_IF, light(cl, 0.35)), (R_LUM, "w")):
        ax.add_patch(plt.Circle((0, 0), rho, fc=fc, ec="k", lw=0.8))
    tx = 0.5  # thickness of the section as drawn (exaggerated)
    ax.add_patch(Rectangle((h, -ymax - 0.5), tx, 2 * ymax + 1.0, fc="w", ec="k", lw=1.2, zorder=5, alpha=0.9))
    ax.annotate("", xy=(h + tx + 0.25, 0), xytext=(R_OUT + 3.2, 0), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.6, mutation_scale=12), zorder=6)
    ax.text(R_OUT + 1.9, 0.5, "beam", fontsize=8.5, fontweight="bold", ha="center", va="bottom")
    ax.text(h + tx + 0.3, ymax + 0.6, "section", fontsize=8.5, fontweight="bold", ha="left", va="bottom")
    ax.plot([0, h], [-6.0, -6.0], color="k", lw=0.8)
    ax.plot([0, 0], [-6.2, -5.8], color="k", lw=0.8)
    ax.plot([h, h], [-6.2, -5.8], color="k", lw=0.8)
    ax.text(h / 2, -5.85, "%.2f r" % (h / R_IF), fontsize=8, ha="center", va="bottom")
    # inset in the lumen: thickness along the beam (horizontal), 600 nm band along the section (vertical)
    s = 6.4  # magnification of the inset
    x0, yc = -3.0, 0.3
    wv, hv = t_um * s, band * s
    ax.add_patch(Polygon([[x0, yc - hv / 2 - 0.7], [x0 + wv, yc - hv / 2 - 0.7], [x0 + wv, yc - hv / 2], [x0, yc + hv / 2]], closed=True, fc=light(cl, 0.35), ec="none", zorder=7))
    ax.add_patch(Polygon([[x0, yc + hv / 2 + 0.7], [x0 + wv, yc + hv / 2 + 0.7], [x0 + wv, yc - hv / 2], [x0, yc + hv / 2]], closed=True, fc=light(cu, 0.35), ec="none", zorder=7))
    ax.add_patch(Rectangle((x0, yc - hv / 2 - 0.7), wv, hv + 1.4, fill=False, ec="k", lw=1.0, zorder=9))
    ax.plot([x0, x0 + wv], [yc + hv / 2, yc - hv / 2], color="k", lw=1.2, zorder=8)
    ax.text(x0 + wv / 2, yc - hv / 2 - 0.85, "%d nm" % round(t_um * 1000), fontsize=7.5, ha="center", va="top", zorder=9)
    ax.annotate("", xy=(x0 + wv + 0.4, yc - hv / 2), xytext=(x0 + wv + 0.4, yc + hv / 2), arrowprops=dict(arrowstyle="<|-|>", color="k", lw=0.8, mutation_scale=6, shrinkA=0, shrinkB=0), zorder=9)
    ax.text(x0 + wv + 0.6, yc, "%d nm" % (round(band * 100) * 10), fontsize=7.5, ha="left", va="center", zorder=9)
    ax.text(x0 + wv + 0.6, yc + hv / 2 + 0.05, "%d" % round(incl) + chr(176), fontsize=7.5, ha="left", va="bottom", zorder=9)
    ax.set_xlim(-R_OUT - 0.4, R_OUT + 3.6)
    ax.set_ylim(-R_OUT - 3.6, R_OUT + 5.0)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.02, 0.98, "b", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="top")

    # ---- c: the section as the beam sees it
    ax = fig.add_axes([5.2 / FW, 0.0, 2.0 / FW, 1])
    XL = 5.6
    regions = []
    for ylo, yhi, cols in ((-ymax, -y2, (cu,)), (-y2, -y1, (cu, cl)), (-y1, y1, (cl,)), (y1, y2, (cu, cl)), (y2, ymax, (cu,))):
        fc = light(np.mean(cols, axis=0), 0.6)
        pat = Rectangle((0, ylo), XL, yhi - ylo, fc=fc, ec="none")
        ax.add_patch(pat)
        for c in cols:
            ang = np.deg2rad(-a_up if c is cu else a_lo)
            d = np.array([np.cos(ang), np.sin(ang)])
            n = np.array([-d[1], d[0]])
            for o in np.arange(-8, 8, 0.2):
                p = np.array([XL / 2, 0.0]) + o * n
                (ln,) = ax.plot([p[0] - 9 * d[0], p[0] + 9 * d[0]], [p[1] - 9 * d[1], p[1] + 9 * d[1]], color=c * 0.7, lw=0.7)
                ln.set_clip_path(pat)
        regions.append(pat)
    ax.add_patch(Rectangle((0, -ymax), XL, 2 * ymax, fill=False, ec="k", lw=1.2, zorder=5))
    for y in (-y2, -y1, y1, y2):
        ax.plot([0, XL], [y, y], color="k", lw=0.6, ls=(0, (4, 3)), zorder=5)
    # the scanned area: boundary 8 deg from the fast scan axis, band centre 10 rows below its upper edge
    fw, fh = W * STEP_SCAN_NM / 1000, H * STEP_SCAN_NM / 1000
    rot = np.deg2rad(slope)
    Rm = np.array([[np.cos(rot), -np.sin(rot)], [np.sin(rot), np.cos(rot)]])
    I = np.load(paths.out("direction_interface.npz"))
    row_b = float(np.nanmedian(I["scan01|Blind_patch|y0"])) * STEP_SCAN_NM / 1000
    corners = np.array([[0, 0], [fw, 0], [fw, -fh], [0, -fh], [0, 0]]) - np.array([fw / 2, -row_b])
    xy = corners @ Rm.T + np.array([XL / 2, 0.5 * (y1 + y2)])
    ax.plot(xy[:, 0], xy[:, 1], color="k", lw=1.8, zorder=8)
    ax.plot(xy[:, 0], xy[:, 1], color="w", lw=0.8, zorder=9)
    ax.text(XL / 2, -ymax - 0.25, "scanned area: white outline", fontsize=7.5, ha="center", va="top")
    ax.plot([0.9, 1.9], [ymax + 0.45, ymax + 0.45], color="k", lw=2.5, solid_capstyle="butt")
    ax.text(1.4, ymax + 0.6, "1 " + chr(181) + "m", fontsize=8, fontweight="bold", ha="center", va="bottom")
    ax.annotate("", xy=(XL, ymax + 0.45), xytext=(XL - 1.6, ymax + 0.45), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.2, mutation_scale=10))
    ax.text(XL - 0.8, ymax + 0.6, "cell axis", fontsize=8, ha="center", va="bottom")
    ax.set_xlim(-0.35, XL + 0.35)
    ax.set_ylim(-ymax - 0.9, ymax + 1.3)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.02, 0.98, "c", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="top")
    save(fig, paths.out("figures", "figS_section_geometry"))


if __name__ == "__main__":
    main()
