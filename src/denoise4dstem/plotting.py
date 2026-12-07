"""Figure style (ported from paper/style.py): images without axes, white scale bars, bold lowercase
panel letters, magma for diffraction, grey for real-space maps, cyclic hue for orientation."""

from __future__ import annotations

from pathlib import Path
from typing import Optional, Sequence

import matplotlib as mpl
import matplotlib.colors as mc
import numpy as np

BLUE = "#0070C0"
CRIMSON = "crimson"
GAUSS = "#1f77b4"
GREY = "0.55"
ORANGE = "#e8892b"
B200 = "#3a7bd5"
PURPLE = "#7b3294"
METHOD = {"flattened": "0.72", "Gaussian": "0.35", "N2N": "#8ec1ea", "N2N + $\\sigma$1": BLUE, "c2": PURPLE}


def apply() -> None:
    """Set the paper rcParams (Agg backend)."""
    mpl.use("Agg")
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7,
            "axes.titlesize": 7.5,
            "axes.labelsize": 7,
            "xtick.labelsize": 6.5,
            "ytick.labelsize": 6.5,
            "legend.fontsize": 6.5,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2.5,
            "ytick.major.size": 2.5,
            "savefig.facecolor": "white",
            "figure.facecolor": "white",
            "pdf.fonttype": 42,
            "axes.spines.top": False,
            "axes.spines.right": False,
        }
    )


def panel(ax, s: str, x: float = -0.02, y: float = 1.02, img: bool = False) -> None:
    """Bold panel letter (inside the image, white, if ``img``)."""
    if img:
        ax.text(
            0.03,
            0.97,
            s,
            transform=ax.transAxes,
            fontsize=9,
            fontweight="bold",
            color="w",
            ha="left",
            va="top",
        )
    else:
        ax.text(x, y, s, transform=ax.transAxes, fontsize=9, fontweight="bold", ha="right", va="bottom")


def label(ax, s: str, loc: str = "tr", color: str = "w", fs: float = 6.5) -> None:
    """Short label in a corner (``loc`` = t/b + l/r)."""
    x, ha = (0.97, "right") if loc[1] == "r" else (0.03, "left")
    y, va = (0.97, "top") if loc[0] == "t" else (0.03, "bottom")
    bb = dict(fc="k", alpha=0.45, ec="none", pad=1.2) if color == "w" else None
    ax.text(x, y, s, transform=ax.transAxes, color=color, fontsize=fs, ha=ha, va=va, bbox=bb)


def scalebar(
    ax,
    length_px: float,
    text: str,
    color: str = "w",
    loc: str = "br",
    frac_y: float = 0.06,
    lw: float = 2.0,
    fs: float = 6,
) -> None:
    """Scale bar of ``length_px`` data units (set the axis limits first)."""
    x0, x1 = ax.get_xlim()
    y0, y1 = ax.get_ylim()
    W = abs(x1 - x0)
    Hh = abs(y1 - y0)
    xs = (max(x0, x1) - 0.06 * W - length_px) if loc[1] == "r" else (min(x0, x1) + 0.06 * W)
    top = y0 > y1
    yb = (max(y0, y1) - frac_y * Hh) if top else (min(y0, y1) + frac_y * Hh)
    ax.plot([xs, xs + length_px], [yb, yb], color=color, lw=lw, solid_capstyle="butt")
    tx, ha = (xs + length_px, "right") if loc[1] == "r" else (xs, "left")
    ax.text(
        tx,
        yb - (0.025 * Hh if top else -0.025 * Hh),
        text,
        color=color,
        fontsize=fs,
        ha=ha,
        va="bottom" if top else "top",
    )


def bare(ax) -> None:
    """No ticks, no spines."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def orient_rgb(
    phi_deg: Sequence[float], alpha: Optional[Sequence[float]] = None, s: float = 0.75, v: float = 0.92
) -> np.ndarray:
    """Cyclic (180 deg) hue colours for orientations, optional per-item alpha."""
    hsv = np.zeros((len(phi_deg), 3))
    hsv[:, 0] = (np.asarray(phi_deg) % 180) / 180
    hsv[:, 1] = s
    hsv[:, 2] = v
    rgb = mc.hsv_to_rgb(hsv)
    return rgb if alpha is None else np.concatenate([rgb, np.asarray(alpha)[:, None]], 1)


def colour_wheel(ax_parent, rect=(0.72, 0.72, 0.26, 0.26)):
    """Orientation legend: hue ring repeating every 180 deg."""
    a = ax_parent.inset_axes(rect, projection="polar")
    th = np.linspace(0, 2 * np.pi, 361)
    for k in range(len(th) - 1):
        a.bar(
            (th[k] + th[k + 1]) / 2,
            0.45,
            width=th[1] - th[0],
            bottom=0.55,
            color=orient_rgb([np.rad2deg(th[k])])[0],
            lw=0,
        )
    a.set_theta_zero_location("N")
    a.set_theta_direction(1)
    a.set_yticks([])
    a.set_xticks([])
    a.set_ylim(0, 1)
    a.spines["polar"].set_visible(False)
    a.patch.set_alpha(0)
    for ang, t in ((0, "0°"), (90, "90°")):
        a.text(np.deg2rad(ang), 1.38, t, ha="center", va="center", fontsize=6.5)
    return a


def save(fig, path: Path, dpi: int = 220) -> None:
    """Write ``path``.pdf and ``path``.png.  The environment variable FIG_SUFFIX is appended to the file name, so that
    a variant of a figure can be written beside the current one."""
    import os

    path = Path(path)
    path = path.with_name(path.name + os.environ.get("FIG_SUFFIX", ""))
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(path.with_suffix(".png"), dpi=dpi, bbox_inches="tight")


# ---- deck-style diffraction panels -------------------------------------------------------------
def framed(ax, color: str = "0.35", lw: float = 0.5) -> None:
    """No ticks, thin frame on all four sides."""
    ax.set_xticks([])
    ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(True)
        s.set_linewidth(lw)
        s.set_edgecolor(color)


def pattern(
    ax,
    img: np.ndarray,
    lo: float = 1.0,
    hi: float = 99.7,
    lim: Optional[Sequence[float]] = None,
    cmap: str = "magma",
    interpolation: str = "bilinear",
):
    """Diffraction pattern on white: NaN (outside the annulus) is white, colour limits from percentiles
    of the finite pixels (no clipping of the background to black)."""
    import matplotlib.pyplot as plt

    v = np.asarray(img, float)
    fin = np.isfinite(v)
    vmin, vmax = np.percentile(v[fin], [lo, hi])
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad("white")
    h = ax.imshow(np.ma.masked_invalid(v), cmap=cm, vmin=vmin, vmax=vmax, interpolation=interpolation)
    if lim is not None:
        ax.set_xlim(lim[0], lim[1])
        ax.set_ylim(lim[1], lim[0])
    framed(ax)
    return h


def ring_profile(img: np.ndarray, centre: float, r: float, half: int = 3, n: int = 360) -> np.ndarray:
    """Mean over r-half..r+half (px) of a Cartesian image vs azimuth (n samples, 0..360 deg,
    0 = down, counter-clockwise as in the polar grid)."""
    from scipy.ndimage import map_coordinates

    t = np.deg2rad(np.arange(n) * 360.0 / n)
    rr = np.arange(r - half, r + half + 1)[:, None]
    v = map_coordinates(
        np.nan_to_num(np.asarray(img, float)), [centre + rr * np.cos(t), centre + rr * np.sin(t)], order=1
    )
    return v.mean(0)


def dose_label(d) -> str:
    """Dose in multiples of scan 1 as a fraction: 0.25 -> '1/4', 2 -> '2'."""
    d = float(d)
    return "%g" % d if d >= 1 else "1/%g" % (1 / d)
