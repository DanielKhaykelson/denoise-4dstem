"""Write notebooks/04_direction_map.ipynb, the user notebook that turns denoised patterns into a direction map.
usage: python scripts/make_user_notebook_04.py
"""
import io
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

CELLS = [
    ("markdown", """# 4. From denoised patterns to a map

**What this notebook does.** It takes the denoised patterns of one scan (written by `03_denoise.ipynb`) and makes a
map of the direction of the brightest reflection at every scan position, one pattern per position, without averaging
over neighbors.

**The steps inside `direction_map`:**

1. Smooth each pattern with a 1-px Gaussian and take its local maxima as candidate peaks.
2. Keep the brightest peak that lies on one of the rings you name (`RINGS`).
3. Measure how bright a peak of noise can be: the brightest peak *between* the rings, where there is no reflection,
   at every position. A position is kept if its on-ring peak is brighter than 99 % of these.
4. Return the azimuth of the peak. For a fiber reflection such as cellulose (200), the fiber axis is perpendicular to
   it.

**What you need to edit:** the path and the ring radii."""),
    ("code", """DENOISED = r"denoised.h5"   # the cube saved by 03_denoise.ipynb (ny, nx, H, W), centered on the direct beam
RINGS = (43, 64)            # radii of your reflections, in pixels from the centre (read them from the plot below)
TOL = 6                     # half-width of the band around each ring, in pixels
RMIN, RMAX = 36, 100        # the radial range that holds data (as in notebook 3)
TRUTH = r"../data/toy_cellulose_sim.h5"   # only for the toy data: the true directions, for the check at the end"""),
    ("markdown", """**Load the patterns and check the ring radii.** The curve is the radial profile of the mean pattern; the shaded
bands are `RINGS` ± `TOL`. Each band should sit on a maximum, with clear space between the bands."""),
    ("code", """import sys; sys.path.insert(0, '../src')   # not needed after `pip install -e .`
import numpy as np

%matplotlib inline
import matplotlib.pyplot as plt
from denoise4dstem.io import load_cube
from denoise4dstem.mapping import direction_map, angle_difference
from denoise4dstem.plotting import orient_rgb

cube = np.asarray(load_cube(DENOISED))
ny, nx, H, W = cube.shape
yy, xx = np.mgrid[:H, :W]; r = np.hypot(yy - (H - 1) / 2, xx - (W - 1) / 2)
mean = cube.reshape(-1, H, W).mean(0)
radii = np.arange(RMIN, RMAX)
profile = [mean[(r >= k) & (r < k + 1)].mean() for k in radii]
fig, ax = plt.subplots(figsize=(6, 3)); ax.plot(radii, profile, 'k')
for q in RINGS: ax.axvspan(q - TOL, q + TOL, color='tab:red', alpha=0.2)
ax.set_xlabel('radius [px]'); ax.set_ylabel('mean intensity');"""),
    ("markdown", "**Make the map.** A few seconds for a thousand patterns."),
    ("code", """azimuth, height, threshold = direction_map(cube, RINGS, TOL, RMIN, RMAX)
fiber = (azimuth + 90) % 180          # the fiber axis is perpendicular to an equatorial reflection
print("a direction was found at %.0f %% of the positions (peak threshold %.3g)" % (100 * np.isfinite(azimuth).mean(), threshold))"""),
    ("markdown", """**Look at it.** Left: the direction as color, with a line every third position; positions without a direction are
grey. Right: the height of the peak, which shows where the reflections are strong."""),
    ("code", """rgb = orient_rgb(np.nan_to_num(fiber).ravel()).reshape(ny, nx, -1)[..., :3]
rgb[~np.isfinite(fiber)] = 0.8
fig, axs = plt.subplots(1, 2, figsize=(10, 4.8))
axs[0].imshow(rgb, interpolation='nearest')
for i in range(1, ny, 3):
    for j in range(1, nx, 3):
        if np.isfinite(fiber[i, j]):
            t = np.deg2rad(fiber[i, j]); dx, dy = 1.1 * np.cos(t), -1.1 * np.sin(t)
            axs[0].plot([j - dx, j + dx], [i - dy, i + dy], 'k', lw=1.2)
axs[0].set_xlim(-0.5, nx - 0.5); axs[0].set_ylim(ny - 0.5, -0.5)
axs[0].set_title('fiber direction, one pattern per position')
im = axs[1].imshow(height, cmap='magma'); axs[1].set_title('height of the brightest on-ring peak')
plt.colorbar(im, ax=axs[1], fraction=0.046)
for a in axs: a.set_xticks([]); a.set_yticks([])
plt.tight_layout()"""),
    ("markdown", """**Check against the truth (toy data only).** The toy scan is a simulation, so the true direction at every position
is known. Skip this cell for your own data; there, repeat the scan and compare the two maps instead."""),
    ("code", """import h5py, os
if os.path.exists(TRUTH):
    with h5py.File(TRUTH, 'r') as f:
        alpha, amp, crystalline = f['truth/alpha'][:], f['truth/amp'][:], f['truth/crystalline'][:]
    strongest = np.nanargmax(np.where(np.isnan(alpha), -1, amp), axis=2)[..., None]
    true_direction = np.take_along_axis(alpha, strongest, axis=2)[..., 0]
    found = np.isfinite(fiber)
    err = angle_difference(fiber, true_direction)
    print("positions with cellulose: a direction was found at %.0f %%" % (100 * found[crystalline].mean()))
    print("positions without cellulose: a direction was found at %.0f %% (false)" % (100 * found[~crystalline].mean()))
    print("median error of the direction: %.1f deg; within 10 deg: %.0f %%" % (np.nanmedian(err[found & crystalline]), 100 * (err[found & crystalline] < 10).mean()))"""),
    ("markdown", """## Reading the result

- The map has one direction per position. Where two sets of reflections overlap, it shows the stronger one.
- The directions are in the frame of the detector. To draw them on the image of the scan, you need the rotation
  between the scan axes and the detector axes of your microscope.
- The threshold removes most positions without reflections, not all of them. Raise `noise_percentile` in
  `direction_map` for a stricter map, and compare with a second scan of the same area where you can.
- To see what the denoising gained, run the same cell on the standard patterns: in notebook 3, save
  `ref['cartesian']` in the same way and set `DENOISED` to that file."""),
]


def cell(i, kind, src):
    lines = src.split("\n")
    c = {"cell_type": kind, "id": "c%02d" % i, "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


if __name__ == "__main__":
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
    nb = {"cells": [cell(i, k, s) for i, (k, s) in enumerate(CELLS)], "metadata": meta, "nbformat": 4, "nbformat_minor": 5}
    json.dump(nb, io.open(ROOT / "notebooks" / "04_direction_map.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote notebooks/04_direction_map.ipynb")
