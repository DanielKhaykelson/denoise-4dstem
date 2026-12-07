"""Draft figure 5: the volume behind the maps, and its multislice simulation.
a  model of the scanned area, to scale: one section, 200 nm thick, in which the two layers meet at an inclined
   interface, so that the beam passes through both in a band along the measured boundary (straight-line fit of the
   boundary row of every scan column, outputs/direction_interface.npz; centre and width of the band from the ramp of
   the two (200) intensities, outputs/layer_share.json); the dashed line is the interface at the bottom face.  Lines = fibril direction of each layer (circular mean of the map).
b  the specimen columns that were simulated at the three positions (sim/abtem_two_layers.py): cellulose I-beta
   rods, 16 x 16 nm wide, 200 nm thick (height drawn compressed), each rod at its simulated place and direction;
   colour = layer, shade = turn of the rod about its own axis (random).
c  multislice (abTEM) diffraction of those columns, mean of 6 columns, noiseless.
d  the measured blind-patch frames at the same positions.
Which way the interface is inclined cannot be read from a projection: it is drawn, not measured.
-> outputs/figures/fig5_volume          usage: python scripts/fig5_volume.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np
from matplotlib.patches import Polygon

import fig_paper as fp
from denoise4dstem import sim
from denoise4dstem.benchmark import scan01_index
from denoise4dstem.config import CAL_SCAN, STEP_SCAN_NM, dataset, load_paths
from denoise4dstem.geometry import Cart
from denoise4dstem.plotting import orient_rgb, save

import matplotlib.pyplot as plt  # noqa: E402

H, W, RMAX = fp.H, fp.W, fp.RMAX
YAW, EL, T = np.deg2rad(-24.0), np.deg2rad(38.0), 3.2  # view angles; sheet thickness (scan positions, exaggerated)
YAW_A, EL_A = np.deg2rad(-40.0), np.deg2rad(30.0)  # panel a: view angles
THICK_NM = 200.0  # section thickness; panel a is drawn to scale
T_A = THICK_NM / STEP_SCAN_NM
COL = 40  # scan column of the three positions
ZS = 0.18  # height compression of the simulated columns in b


def proj(x, y, z, yaw=YAW, el=EL):
    """(column, row, height) -> drawing plane; rows run towards the viewer."""
    x, y, z = np.asarray(x, float), np.asarray(y, float), np.asarray(z, float)
    u = x * np.cos(yaw) + y * np.sin(yaw)
    d = -x * np.sin(yaw) + y * np.cos(yaw)
    return u, -d * np.sin(el) + z * np.cos(el)


def proj_a(x, y, z):
    """the view of panel a."""
    return proj(x, y, z, YAW_A, EL_A)


def cmean(a):
    return np.degrees(np.angle(np.nanmean(np.exp(2j * np.deg2rad(a)))) / 2) % 180


def fibril(az):
    """in-plane fibril direction (column, row) of an arc azimuth (row = cos, column = sin)."""
    t = np.deg2rad(az)
    return np.cos(t), -np.sin(t)


def colour(az, light=0.0):
    c = orient_rgb(np.array([(az + 90) % 180]))[0, :3]
    return c + (1 - c) * light


def slab(ax, xy, z0, az, zorder):
    """a sheet: outline xy (n, 2) in scan units, bottom at z0, fibrils drawn on its top face."""
    c = colour(az)
    n = len(xy)
    for i in range(n):  # side faces that look towards the viewer
        a, b = xy[i], xy[(i + 1) % n]
        nx, ny = b[1] - a[1], -(b[0] - a[0])
        if -nx * np.sin(YAW) + ny * np.cos(YAW) <= 0:
            continue
        u, v = proj([a[0], b[0], b[0], a[0]], [a[1], b[1], b[1], a[1]], [z0, z0, z0 + T, z0 + T])
        ax.add_patch(Polygon(np.c_[u, v], closed=True, fc=c * 0.6, ec="k", lw=0.8, zorder=zorder))
    u, v = proj(xy[:, 0], xy[:, 1], z0 + T)
    top = Polygon(np.c_[u, v], closed=True, fc=colour(az, 0.55), ec="k", lw=0.9, zorder=zorder + 1)
    ax.add_patch(top)
    dx, dy = fibril(az)
    for o in np.arange(-80, 80, 1.5):
        p0 = np.array([W / 2, H / 2]) + o * np.array([-dy, dx])
        u, v = proj(p0[0] + np.array([-90, 90]) * dx, p0[1] + np.array([-90, 90]) * dy, z0 + T)
        (ln,) = ax.plot(u, v, color=c * 0.55, lw=1.0, zorder=zorder + 2)
        ln.set_clip_path(top)


def wedge(ax, edge, half, az_up, az_lo, thick):
    """One section (W x H positions, height ``thick``) in which the two layers meet at an inclined interface: the
    interface reaches the top face at row edge(x) + half and the bottom face at row edge(x) - half, so the upper
    layer lies over the lower one in the band between.  Drawn: top face, front face (row H), right face (column W)."""
    cu, cl = colour(az_up), colour(az_lo)
    xs = np.linspace(0, W, 25)
    # front face: lower layer only
    u, v = proj_a([0, W, W, 0], [H, H, H, H], [0, 0, thick, thick])
    ax.add_patch(Polygon(np.c_[u, v], closed=True, fc=cl * 0.6, ec="k", lw=0.8, zorder=3))
    # right face: the cut through the interface
    yb, yt = edge(W) - half, edge(W) + half
    for ys, zs, c in (([0, yb, yt, 0], [0, 0, thick, thick], cu), ([yb, H, H, yt], [0, 0, thick, thick], cl)):
        u, v = proj_a([W] * 4, ys, zs)
        ax.add_patch(Polygon(np.c_[u, v], closed=True, fc=c * 0.6, ec="k", lw=0.8, zorder=3))
    # top face: upper layer down to the line where the interface comes out, lower layer beyond it
    tops = (
        (np.r_[np.c_[xs, np.zeros_like(xs)], np.c_[xs[::-1], edge(xs[::-1]) + half]], az_up),
        (np.r_[np.c_[xs, edge(xs) + half], np.c_[xs[::-1], np.full_like(xs, H)]], az_lo),
    )
    for xy, az in tops:
        u, v = proj_a(xy[:, 0], xy[:, 1], thick)
        top = Polygon(np.c_[u, v], closed=True, fc=colour(az, 0.55), ec="k", lw=0.9, zorder=5)
        ax.add_patch(top)
        dx, dy = fibril(az)
        for o in np.arange(-80, 80, 1.5):
            p0 = np.array([W / 2, H / 2]) + o * np.array([-dy, dx])
            u, v = proj_a(p0[0] + np.array([-90, 90]) * dx, p0[1] + np.array([-90, 90]) * dy, thick)
            (ln,) = ax.plot(u, v, color=colour(az) * 0.55, lw=1.0, zorder=6)
            ln.set_clip_path(top)
    # where the lower layer ends underneath (the interface at the bottom face), seen through the upper layer
    u, v = proj_a(xs, edge(xs) - half, thick)
    ax.plot(u, v, color="k", lw=1.1, ls=(0, (4, 3)), zorder=8)


def beam(ax, x, y, ztop, label, h=13.0):
    u, v = proj_a([x, x], [y, y], [ztop + h, ztop + 0.3])
    ax.annotate("", xy=(u[1], v[1]), xytext=(u[0], v[0]), arrowprops=dict(arrowstyle="-|>", color="k", lw=1.8, mutation_scale=13, shrinkA=0, shrinkB=0), zorder=30)
    ax.text(u[0], v[0] + 0.8, label, fontsize=10, fontweight="bold", ha="center", va="bottom", zorder=30)


def column(ax, rods, cols, box, thick):
    """the simulated column: every rod as a segment through the box, at its simulated place, direction and height."""
    hb = box / 2
    segs = []
    rods = rods * np.array([1, 0.1, 0.1, 1, 1])  # A -> nm
    for li, yc, zc, ang, roll in rods:
        layer = rods[rods[:, 0] == li]
        phl = np.deg2rad(np.median(layer[:, 3]))  # direction of the layer (detector rows -> columns)
        ph = np.deg2rad(ang)
        c = np.array([yc * np.cos(phl), -yc * np.sin(phl)])  # rod centre (column, row)
        d = np.array([np.sin(ph), np.cos(ph)])  # rod direction (column, row)
        lo, hi = -1e9, 1e9
        for k in range(2):  # clip the line c + s d to the box
            if abs(d[k]) > 1e-9:
                s1, s2 = (-hb - c[k]) / d[k], (hb - c[k]) / d[k]
                lo, hi = max(lo, min(s1, s2)), min(hi, max(s1, s2))
            elif abs(c[k]) > hb:
                lo, hi = 1, 0
        if hi - lo < 0.15 * box:
            continue
        a, b = c + lo * d, c + hi * d
        depth = -(a[0] + b[0]) / 2 * np.sin(YAW) + (a[1] + b[1]) / 2 * np.cos(YAW) + 3 * zc * ZS
        segs.append((depth, a, b, zc * ZS, int(li), roll))
    z1 = thick * ZS
    corners = lambda z: proj([-hb, hb, hb, -hb, -hb], [-hb, -hb, hb, hb, -hb], [z] * 5)
    ax.plot(*corners(0), color="0.35", lw=0.8, zorder=1)
    for x_, y_ in ((-hb, -hb), (hb, -hb)):  # back edges
        ax.plot(*proj([x_, x_], [y_, y_], [0, z1]), color="0.35", lw=0.8, zorder=1)
    for _, a, b, z, li, roll in sorted(segs, key=lambda s: s[0]):
        shade = 0.55 * abs(((roll % 180) / 90.0) - 1.0)  # turn about the rod axis -> lighter / darker
        ax.plot(*proj([a[0], b[0]], [a[1], b[1]], [z, z]), color=cols[li] * 0.8 + (1 - cols[li] * 0.8) * shade, lw=1.5, solid_capstyle="round", zorder=5)
    for x_, y_ in ((-hb, hb), (hb, hb)):  # front edges
        ax.plot(*proj([x_, x_], [y_, y_], [0, z1]), color="0.35", lw=0.8, zorder=9)
    ax.plot(*corners(z1), color="0.35", lw=0.8, zorder=9)
    u, v = proj([-hb, hb, hb, -hb, -hb, hb, hb, -hb], [-hb, -hb, hb, hb] * 2, [0] * 4 + [z1] * 4)
    ax.set_xlim(u.min() - 6, u.max() + 6)
    ax.set_ylim(v.min() - 5, v.max() + 3)
    ax.set_aspect("equal")
    ax.axis("off")
    return proj([0], [0], [z1])


def main() -> None:
    paths = load_paths()
    ds = dataset("scan01")
    grid = scan01_index("scan01", ds.W).reshape(H, W)
    P = np.load(paths.out("real_full", "scan01_Blind_patch.npz"))["X"].astype(np.float32)
    bp = np.load(paths.out("real_maps.npz"))["scan01|Blind patch|az"].astype(float)
    I = np.load(paths.out("direction_interface.npz"))
    both = I["scan01|Blind_patch|both"]
    y0, w = I["scan01|Blind_patch|y0"], I["scan01|Blind_patch|w"]
    up = fp.dd(bp, 154) < fp.dd(bp, 54)
    a_up, a_lo = cmean(bp[up]), cmean(bp[~up])
    fit = np.polyfit(np.arange(W), y0, 1)
    # the band in which the beam passes through both layers: the ramp of the two (200) intensities across the
    # boundary (scripts/figS_layer_share.py), its centre and width measured at right angles to the boundary
    R = json.load(open(paths.out("layer_share.json")))["scan01|standard"]
    cosb = np.cos(np.arctan(fit[0]))
    half = 0.5 * R["ramp_width_nm"] / STEP_SCAN_NM / cosb
    edge = lambda x: np.polyval(fit, x) + R["ramp_centre_positions"] / cosb
    incl = np.degrees(np.arctan(THICK_NM / R["ramp_width_nm"]))
    print("band %.0f nm wide, interface %.1f deg to the section plane" % (R["ramp_width_nm"], incl))
    zone = np.flatnonzero(both[:, COL])
    rows = (3, int(zone[len(zone) // 2]), 26)
    Z = np.load(sim.SIM / "abtem_two_layers.npz")
    box, thick = float(Z["box_A"]) / 10, float(Z["thickness_A"]) / 10  # nm

    C = Cart(float(ds.rmin), ds.nr, ds.nth, int(min(ds.rmin + ds.nr - 2, 94)))
    cen = C.r.shape[0] / 2
    vis = (~C.out) & (C.r <= RMAX)
    cart = lambda p: np.where(vis, C(p), np.nan)
    model = []
    for D in Z["patterns"]:
        p = sim.polar(D.astype(np.float32))
        model.append(p - np.median(p, axis=1, keepdims=True))

    FW = 7.2
    PS = 1.2
    FH = 3 * PS
    LW = FW - 3 * PS - 0.06
    fig = plt.figure(figsize=(FW, FH))
    ax = fig.add_axes([0, 0, LW / FW, 1])
    ax.set_aspect("equal")
    ax.axis("off")
    lo = np.array([[0, edge(0) - half], [W, edge(W) - half], [W, H], [0, H]])
    hi = np.array([[0, 0], [W, 0], [W, edge(W) + half], [0, edge(0) + half]])
    wedge(ax, edge, half, a_up, a_lo, T_A)
    for k, r_ in enumerate(rows):
        beam(ax, COL, r_, T_A, str(k + 1), h=9.0)
    u, v = proj_a(3, 1.5, T_A)
    ax.text(u + 1.5, v + 2.6, "upper layer", fontsize=9.5, fontweight="bold", ha="left", va="bottom", zorder=40)
    u, v = proj_a(4, H - 4, T_A)
    ax.text(u, v, "lower layer", fontsize=9.5, fontweight="bold", ha="left", va="center", zorder=40, bbox=fp.WBOX)
    # measured parameters of the model, on the cut face
    yb, yt = edge(W) - half, edge(W) + half
    u, v = proj_a([W, W], [yb, yt], [0, 0])
    ax.annotate("", xy=(u[0], v[0] - 1.4), xytext=(u[1], v[1] - 1.4), arrowprops=dict(arrowstyle="<|-|>", color="k", lw=1.0, mutation_scale=8, shrinkA=0, shrinkB=0), zorder=30)
    ax.text(u.mean() + 0.8, v.mean() - 2.2, "%d nm" % (round(R["ramp_width_nm"] / 10) * 10), fontsize=8.5, fontweight="bold", ha="left", va="top", zorder=30)
    u, v = proj_a([W, W], [H, H], [0, T_A])
    ax.text(u[0] + 0.9, v[0] + 0.2, "%d nm thick" % THICK_NM, fontsize=8.5, fontweight="bold", ha="left", va="top", zorder=30)
    Lb = 500 / STEP_SCAN_NM
    u, v = proj_a([W - 3 - Lb, W - 3], [H + 2.5, H + 2.5], 0)
    ax.plot(u, v, color="k", lw=3, solid_capstyle="butt")
    ax.text(u.mean(), v.mean() - 1.0, "500 nm", fontsize=8.5, fontweight="bold", ha="center", va="top", rotation=np.degrees(np.arctan2(v[1] - v[0], u[1] - u[0])))
    uc, vc = proj_a([0, W, W, 0, 0, W, W, 0], [0, 0, H, H, 0, 0, H, H], [0, 0, 0, 0, T_A + 13, T_A + 13, T_A, T_A])
    ax.set_xlim(uc.min() - 1.5, uc.max() + 1.5)
    ax.set_ylim(vc.min() - 5.5, vc.max() + 0.5)
    ax.text(0.02, 0.98, "a", transform=ax.transAxes, fontsize=13, fontweight="bold", ha="left", va="top")

    names = ("upper layer", "both layers", "lower layer")
    cols_pos = ((colour(a_up),), (colour(a_up), colour(a_lo)), (colour(a_lo),))
    for k in range(3):
        y = 1 - (k + 1) * PS / FH
        axc = fig.add_axes([(LW + 0.06) / FW, y, (PS - 0.02) / FW, (PS - 0.02) / FH])
        column(axc, Z["rods_%d" % k], cols_pos[k], box, thick)
        axc.text(0.04, 0.97, "%d" % (k + 1), transform=axc.transAxes, fontsize=10, fontweight="bold", ha="left", va="top")
        if k == 0:
            axc.text(0.97, 0.975, "b", transform=axc.transAxes, fontsize=13, fontweight="bold", ha="right", va="top")
        if k == 2:
            axc.text(0.5, 0.02, "%d x %d x %d nm" % (round(box), round(box), round(thick)), transform=axc.transAxes, fontsize=7.5, ha="center", va="bottom")
        for q, (data, head) in enumerate(((model, "simulated"), ([P[grid[r_, COL]] for r_ in rows], "blind patch"))):
            axp = fig.add_axes([(LW + 0.06 + (q + 1) * PS) / FW, y, (PS - 0.02) / FW, (PS - 0.02) / FH])
            fp.pat(axp, cart(data[k]), cen)
            if k == 0:
                fp.letter(axp, "cd"[q])
                fp.tag(axp, head, dx=0.14, fs=8.5, color=(fp.PINK if q == 1 else "w"))
            if q == 0:
                fp.tag(axp, names[k], loc="bl", fs=8.5)
            if q == 1 and k == 2:
                fp.bar(axp, cen + RMAX - 36 - 0.5 / CAL_SCAN, cen + RMAX - 5, 1.0 / CAL_SCAN, "1 nm$^{-1}$", fs=7.5, lw=2.4)
    save(fig, paths.out("figures", "fig5_volume"))


if __name__ == "__main__":
    main()
