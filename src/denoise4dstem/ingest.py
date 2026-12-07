"""Raw detector data -> clean, recentred frames (dose series) or polar stacks (cell2).

Dose series (beamDamage.hdf5, groups scan_01..scan_06, 512x512 Medipix3 quad):
  quad correction 512 -> 516, hot pixels zeroed, per-frame centre (smoothed argmax + CoM),
  raster/flyback from the descan, scan start from bright-field row coherence, rows with a
  non-linear descan rejected, INTEGER roll to the reference centre, uint16 lzf h5.
cell2 tilt series (intensity (NY, NX, 514, 514)): 514 -> 516 quad expansion, hot mask from
  the scan max, per-pattern beam centre, seam inpaint, polar (r 25..130, 192 azimuths).
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import h5py
import numpy as np
from scipy.ndimage import center_of_mass, gaussian_filter, median_filter

from .config import REF_CENTRE
from .geometry import polar_coords, to_polar

# ---------------------------------------------------------------- dose series (Medipix3 quad)


def timepix_quad_correct(frames: np.ndarray, gap: int = 4) -> np.ndarray:
    """(n, 512, 512) -> (n, 516, 516): insert the 4-pitch chip gap and spread each 3x-wide
    chip-edge pixel's counts over the pitches it covers."""
    a = np.asarray(frames, dtype=np.float32)
    single = a.ndim == 2
    a = a[None] if single else a
    n, H, W = a.shape
    if (H, W) != (512, 512):
        raise ValueError("expected 512x512 frames, got %dx%d" % (H, W))
    h, N = H // 2, H + gap
    out = np.zeros((n, N, N), np.float32)
    out[:, :h, :h] = a[:, :h, :h]
    out[:, :h, h + gap :] = a[:, :h, h:]
    out[:, h + gap :, :h] = a[:, h:, :h]
    out[:, h + gap :, h + gap :] = a[:, h:, h:]
    half = gap // 2
    spans = ((h - 1, h - 1 + half, h - 1), (h + gap - half, h + gap, h + gap))
    for lo, hi, src in spans:
        out[:, lo : hi + 1, :] = out[:, src : src + 1, :].copy() / (half + 1)
    for lo, hi, src in spans:
        out[:, :, lo : hi + 1] = out[:, :, src : src + 1].copy() / (half + 1)
    return out[0] if single else out


def hot_pixels(mean_pattern: np.ndarray, factor: float = 6.0, floor: float = 20.0) -> np.ndarray:
    """Pixels far above their 3x3 median in a time-averaged pattern (counts)."""
    m = np.asarray(mean_pattern, np.float64)
    sm = median_filter(m, 3)
    return m > np.maximum(factor * sm, sm + floor)


def find_centre(pattern: np.ndarray, r: float, rscale: float = 1.2) -> Tuple[float, float]:
    """Direct-beam centre (y, x) px: argmax after smoothing by the probe radius r, then CoM within rscale*r."""
    a = np.asarray(pattern, np.float64)
    H, W = a.shape
    qy0, qx0 = np.unravel_index(np.argmax(gaussian_filter(a, max(r, 1.0), mode="nearest")), (H, W))
    yy, xx = np.mgrid[0:H, 0:W]
    w = np.maximum(a * (np.hypot(yy - qy0, xx - qx0) < r * rscale), 0)
    s = w.sum()
    if s <= 0:
        return float(qy0), float(qx0)
    return float((w * yy).sum() / s), float((w * xx).sum() / s)


def probe_radius(mean_pattern: np.ndarray, cy: float, cx: float) -> Tuple[int, int]:
    """Half-maximum and 10% radii (px) of the direct beam from the radial profile of a mean pattern."""
    yy, xx = np.mgrid[0 : mean_pattern.shape[0], 0 : mean_pattern.shape[1]]
    ri = np.clip(np.hypot(yy - cy, xx - cx).astype(int), 0, 400)
    prof = np.bincount(ri.ravel(), weights=mean_pattern.ravel(), minlength=401) / np.maximum(
        np.bincount(ri.ravel(), minlength=401), 1
    )
    core = prof[:8].mean()
    return int(np.argmax(prof < core / 2)), int(np.argmax(prof < core / 10))


def find_raster(centre_x: np.ndarray, jump_px: float = 10.0) -> Dict:
    """Row period, flyback block and first-scan-frame phase from the descan of the fast-axis centre (px).

    Within a row the centre ramps; the flyback returns it with a large opposite step.  The period
    is the one that makes those jumps cluster in phase; the flyback block is the contiguous run of
    phases carrying >= 25% of the peak jump count, plus 2 settling frames.
    """
    x = np.asarray(centre_x, np.float64)
    x = x[: int(np.sum(np.isfinite(x)))]
    x = np.where(np.isfinite(x), x, np.nanmedian(x))
    d = np.diff(x, prepend=x[0])
    ramp = np.median(d)
    jumps = np.flatnonzero(d * np.sign(ramp) < -abs(jump_px))
    if len(jumps) < 4:
        raise ValueError("only %d flyback jumps found" % len(jumps))
    best_p, best_s = None, -1.0
    for pp in range(25, min(160, len(x) // 8)):
        c = np.bincount(jumps % pp, minlength=pp)
        sc = max(sum(c[(k + j) % pp] for j in range(3)) for k in range(pp)) / len(jumps) - 3.0 / pp
        if sc > best_s:
            best_p, best_s = pp, sc
    period = int(best_p)
    cnt = np.bincount(jumps % period, minlength=period)
    hot = cnt >= max(0.25 * int(cnt.max()), 2)
    k0 = int(np.argmax(cnt))
    lo, hi = k0, k0
    while hot[(lo - 1) % period] and (k0 - lo) < period // 2:
        lo -= 1
    while hot[(hi + 1) % period] and (hi - k0) < period // 2:
        hi += 1
    n_fly = int(min(max((hi - lo + 1) + 2, 1), period - 1))
    start, best = 0, -1
    for k in range(period):
        w = sum(cnt[(k + j) % period] for j in range(n_fly))
        if w > best:
            best, start = w, k
    return dict(
        period=period,
        n_scan=period - n_fly,
        n_flyback=n_fly,
        fly_phase=int(start % period),
        f0_phase=int((start + n_fly) % period),
        confidence=float(best / len(jumps)),
    )


def find_scan_start(signal: np.ndarray, period: int, n_scan: int, n_rows: int, phase: int) -> Dict:
    """First frame of the raster: the start (at the raster phase) maximising the mean row-to-row
    correlation of a per-frame image signal (bright-field fraction)."""
    s = np.asarray(signal, np.float64)
    span = period * n_rows
    if span > len(s):
        raise ValueError("series too short for %d rows" % n_rows)
    hi = len(s) - span + 1
    scores = np.full(hi, -np.inf)
    for f0 in range(int(phase) % period, hi, period):
        g = s[f0 : f0 + span].reshape(n_rows, period)[:, :n_scan]
        if np.all(np.isfinite(g)):
            scores[f0] = float(np.mean([np.corrcoef(g[i], g[i + 1])[0, 1] for i in range(n_rows - 1)]))
    f0 = int(np.argmax(scores))
    return dict(
        f0=f0, row_corr=float(scores[f0]), margin=float(scores[f0] - np.median(scores[np.isfinite(scores)]))
    )


def find_bad_frames(frame_sums: np.ndarray, lo: float = 0.8, hi: float = 1.2) -> np.ndarray:
    """True for frames whose total counts lie within [lo, hi] x median (interrupted readouts fail).
    Stored as ``keep`` in the clean file but NOT applied downstream (as in the paper)."""
    s = np.asarray(frame_sums, np.float64)
    med = float(np.median(s[np.isfinite(s)]))
    return np.isfinite(s) & (s > lo * med) & (s < hi * med)


def friedel_offset(
    img: np.ndarray, iy: int, ix: int, half: int, rmin: float, rmax: float
) -> Tuple[float, float]:
    """Offset (dy, dx) px of the 180-deg symmetry centre of the annulus rmin..rmax from (iy, ix)."""
    W = img[iy - half : iy + half + 1, ix - half : ix + half + 1].astype(float)
    g = np.mgrid[-half : half + 1, -half : half + 1]
    m = (np.hypot(g[0], g[1]) >= rmin) & (np.hypot(g[0], g[1]) <= rmax)
    W = np.where(m, W - W[m].mean(), 0.0)
    C = np.fft.fftshift(np.fft.ifft2(np.fft.fft2(W) * np.conj(np.fft.fft2(W[::-1, ::-1]))).real)
    k = np.unravel_index(C.argmax(), C.shape)
    if min(k) == 0 or k[0] == C.shape[0] - 1 or k[1] == C.shape[1] - 1:
        return np.nan, np.nan
    sub = []
    for ax in (0, 1):
        cm = C[k[0] - 1, k[1]] if ax == 0 else C[k[0], k[1] - 1]
        cp = C[k[0] + 1, k[1]] if ax == 0 else C[k[0], k[1] + 1]
        den = cm - 2 * C[k] + cp
        sub.append(0.0 if den == 0 else 0.5 * (cm - cp) / den)
    return (k[0] + sub[0] - half) / 2.0, (k[1] + sub[1] - half) / 2.0


def ingest_dose_scan(
    raw_path: str,
    group: str,
    out_path: str,
    r0: Optional[float] = None,
    beam_r: Optional[int] = None,
    n_rows: int = 50,
    centre: Tuple[float, float] = REF_CENTRE,
) -> Dict:
    """Ingest one beamDamage.hdf5 group into ``out_path`` (scanNN_clean.h5 layout).

    r0 / beam_r: centring radius and bright-field aperture (px).  None = measured from this scan
    (the scan_01 recipe: r0 = half-max radius, bright field r < 20 px for the scan start and
    r < r_half + 2 for the map); scans 02-06 hold them fixed at 23 / 25 px so the centring is not
    dose dependent.  Returns a summary dict (also written as attributes).
    """
    CY, CX = centre
    yy, xx = np.mgrid[0:516, 0:516]
    R = np.hypot(yy - CY, xx - CX)
    with h5py.File(raw_path, "r") as f:
        d = f[group]
        nfr = d.shape[0]
        acc, nacc = np.zeros((516, 516)), 0
        for a0 in range(400, min(3200, nfr), 400):
            blk = timepix_quad_correct(np.asarray(d[a0 : a0 + 100], dtype=np.float32))
            acc += blk.sum(0)
            nacc += len(blk)
        m0 = acc / nacc
        hot = hot_pixels(m0)
        r_half, _ = probe_radius(m0, CY, CX)
        measured = r0 is None
        r0 = float(r_half) if measured else float(r0)
        beam_r = int(r_half + 2) if measured else int(beam_r)
        bf_start = R < (20 if measured else beam_r)
        cy_, cx_, bf_, tot_ = (np.zeros(nfr) for _ in range(4))
        for a in range(0, nfr, 200):
            blk = timepix_quad_correct(np.asarray(d[a : min(a + 200, nfr)], dtype=np.float32))
            if hot.any():
                blk[:, hot] = 0.0
            for i, p in enumerate(blk):
                cy_[a + i], cx_[a + i] = find_centre(p, r0)
                bf_[a + i] = p[bf_start].sum()
                tot_[a + i] = p.sum()

    ras = find_raster(cx_)
    per, nsc, nfly = ras["period"], ras["n_scan"], ras["n_flyback"]
    f0 = find_scan_start(bf_ / np.maximum(tot_, 1), per, nsc, n_rows, phase=ras["f0_phase"])["f0"]
    rows = []
    for row in range(n_rows):
        i0 = f0 + row * per
        if i0 + nsc > nfr:
            break
        seg, t = cx_[i0 : i0 + nsc], np.arange(nsc)
        if float((seg - np.polyval(np.polyfit(t, seg, 1), t)).std()) < 2.0:  # descan RMS < 2 px
            rows.append(row)
    idx = np.array([i for row in rows for i in range(f0 + row * per, f0 + row * per + nsc)])
    keep = find_bad_frames(tot_[idx])

    H, W = len(rows), nsc
    cube = np.zeros((H * W, 516, 516), np.uint16)
    with h5py.File(raw_path, "r") as f:
        d = f[group]
        for k, fr in enumerate(idx):
            p = timepix_quad_correct(np.asarray(d[fr : fr + 1], dtype=np.float32))[0]
            if hot.any():
                p[hot] = 0.0
            q = np.roll(np.roll(p, -int(round(cy_[fr] - CY)), axis=0), -int(round(cx_[fr] - CX)), axis=1)
            np.clip(q, 0, 65535, out=q)
            cube[k] = q.astype(np.uint16)

    bfm = R < beam_r
    mean = cube.mean(0)
    bf_map = cube[:, bfm].sum(1).reshape(H, W) / cube.reshape(len(idx), -1).sum(1).reshape(H, W)
    info = dict(
        scan=group,
        period=per,
        n_scan=nsc,
        n_flyback=nfly,
        fly_phase=ras["fly_phase"],
        f0=f0,
        rows=H,
        cols=W,
        ref_cy=CY,
        ref_cx=CX,
        step_nm=50.0,
        r0_centring=r0,
        beam_r=beam_r,
        r_half_measured=r_half,
        row_corr=float(np.mean([np.corrcoef(bf_map[i], bf_map[i + 1])[0, 1] for i in range(H - 1)])),
        flyback_in_kept=int(((idx - ras["fly_phase"]) % per < nfly).sum()),
        n_bad_frames=int((~keep).sum()),
    )
    info["friedel_dy"], info["friedel_dx"] = friedel_offset(mean, int(CY), int(CX), 140, 32, 120)
    with h5py.File(out_path, "w") as f:
        f.create_dataset("frames", data=cube, chunks=(1, 516, 516), compression="lzf")
        for k, v in (
            ("keep", keep),
            ("frame_index", idx),
            ("centre_y", cy_[idx]),
            ("centre_x", cx_[idx]),
            ("bf_map", bf_map),
            ("mean_pattern", mean),
        ):
            f.create_dataset(k, data=v)
        f.attrs.update(info)
    return info


# ---------------------------------------------------------------- cell2 (Medipix quad, 514 px, no descan)


SEAM_BAND = np.r_[254:262]
CELL2_RMIN, CELL2_RMAX, CELL2_NTH = 25, 130, 192


def quad_expand(a: np.ndarray) -> np.ndarray:
    """(..., 514, 514) -> (..., 516, 516): edge pixels 255 / 258 (3x wide) spread over 3 pitches each."""
    if a.shape[-1] != 514:
        raise ValueError("expected 514 px, got %d" % a.shape[-1])

    def expand_axis(x: np.ndarray, ax: int) -> np.ndarray:
        x = np.moveaxis(x, ax, -1)
        o = np.zeros(x.shape[:-1] + (516,), np.float32)
        o[..., 0:255] = x[..., 0:255]
        o[..., 261:516] = x[..., 259:514]
        o[..., 255:258] = (x[..., 255] / 3.0)[..., None]
        o[..., 258:261] = (x[..., 258] / 3.0)[..., None]
        return np.moveaxis(o, -1, ax)

    return expand_axis(expand_axis(a.astype(np.float32), -1), -2)


def seam_bad_mask() -> np.ndarray:
    """516x516 mask of the cell2 seam band (rows/cols 254..261)."""
    m = np.zeros((516, 516), bool)
    m[SEAM_BAND, :] = True
    m[:, SEAM_BAND] = True
    return m


def beam_centre(im: np.ndarray) -> Tuple[float, float]:
    """Per-pattern beam centre (y, x) px: argmax of a sigma-4 smoothed pattern, then CoM of the
    41 px window above 15% of its max."""
    y, x = np.unravel_index(np.argmax(gaussian_filter(im, 4)), im.shape)
    y0, x0 = max(0, y - 20), max(0, x - 20)
    w = im[y0 : min(im.shape[0], y + 21), x0 : min(im.shape[1], x + 21)]
    cy, cx = center_of_mass(np.where(w > 0.15 * w.max(), w, 0.0))
    return y0 + cy, x0 + cx


def inpaint_seam(im: np.ndarray, bad: np.ndarray, rgrid: np.ndarray) -> np.ndarray:
    """Bad pixels <- mean of the good pixels at the same integer radius about this pattern's centre."""
    ri = rgrid.astype(np.int32)
    good = ~bad
    prof = np.bincount(ri[good].ravel(), weights=im[good].ravel(), minlength=ri.max() + 1) / np.maximum(
        np.bincount(ri[good].ravel(), minlength=ri.max() + 1), 1
    )
    out = im.copy()
    out[bad] = prof[ri[bad]]
    return out


def cell2_hot_mask(path: str, nprobe: int = 12) -> np.ndarray:
    """514x514 hot/dead mask from the max over nprobe scan rows (> 8x 3x3 median and > 50 counts)."""
    with h5py.File(path, "r") as f:
        I = f["intensity"]
        mx = np.zeros(I.shape[2:], np.float32)
        for r in np.linspace(0, I.shape[0] - 1, nprobe).astype(int):
            mx = np.maximum(mx, I[r].max(0).astype(np.float32))
    med = median_filter(mx, size=3)
    return (mx > 8 * np.maximum(med, 1)) & (mx > 50)


def cell2_bad_mask(path: str) -> np.ndarray:
    """516x516 mask: seam band | expanded hot pixels."""
    return seam_bad_mask() | (quad_expand(cell2_hot_mask(path).astype(np.float32)[None])[0] > 0)


def cell2_pattern_polar(im: np.ndarray, bad: np.ndarray) -> Tuple[np.ndarray, Tuple[float, float]]:
    """One quad-expanded, bad-zeroed pattern -> (105, 192) polar counts and its centre (y, x)."""
    yy, xx = np.indices((516, 516))
    cy, cx = beam_centre(im)
    im = inpaint_seam(im, bad, np.hypot(yy - cy, xx - cx))
    pc = polar_coords(cy, cx, CELL2_RMIN, CELL2_RMAX - CELL2_RMIN, CELL2_NTH)
    return to_polar(im, pc, mode="constant"), (cy, cx)


def preprocess_cell2(raw_path: str, out_path: str) -> Dict:
    """Full field -> ``<tilt>_polar.npz`` (polar float16 (NY, NX, 105, 192), centres, totals, mask)."""
    bad = cell2_bad_mask(raw_path)
    with h5py.File(raw_path, "r") as f:
        I = f["intensity"]
        NY, NX = I.shape[:2]
        alpha = float(f["alpha_tilt"][0])
        pol = np.zeros((NY, NX, CELL2_RMAX - CELL2_RMIN, CELL2_NTH), np.float16)
        cen = np.zeros((NY, NX, 2), np.float32)
        tot = np.zeros((NY, NX), np.float32)
        for iy in range(NY):
            row = quad_expand(I[iy].astype(np.float32))
            row[:, bad] = 0.0
            for ix in range(NX):
                tot[iy, ix] = row[ix].sum()
                p, cen[iy, ix] = cell2_pattern_polar(row[ix], bad)
                pol[iy, ix] = p.astype(np.float16)
    np.savez_compressed(
        out_path,
        polar=pol,
        centres=cen,
        total=tot,
        bad=bad,
        alpha_tilt=alpha,
        rr=np.arange(CELL2_RMIN, CELL2_RMAX).astype(np.float64),
        nth=CELL2_NTH,
        rmin=CELL2_RMIN,
        rmax=CELL2_RMAX,
    )
    return dict(NY=NY, NX=NX, alpha=alpha, masked_px=int(bad.sum()))
