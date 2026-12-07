"""Rotation between the scan axes and the detector axes, from the descan.

The scans were recorded without descan correction, so the direct beam moves over the detector in proportion to the
probe position: the beam pivots about a point off the specimen, and its tilt changes along the direction in which the
probe moves.  The direction in which the direct beam moves when the probe steps along the fast (slow) axis is
therefore the direction of that scan axis in the diffraction pattern, up to a sign.  A plane is fitted to the
per-frame beam centre saved by the ingest (centre_x, centre_y in scanNN_clean.h5).

Angles: counter-clockwise from +x of the pattern with y up, as in denoise4dstem.mapping.
usage: python scripts/113_scan_rotation.py        -> outputs/scan_rotation.json
"""
import json
import sys
from pathlib import Path

import h5py
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from denoise4dstem.config import dataset, load_paths


def main():
    paths = load_paths()
    out = {}
    for i in range(1, 7):
        with h5py.File(paths.clean_h5(dataset("scan%02d" % i)), "r") as f:
            H, W = int(f.attrs["rows"]), int(f.attrs["cols"])
            cy, cx = f["centre_y"][:].reshape(H, W), f["centre_x"][:].reshape(H, W)
        row, col = np.mgrid[:H, :W]
        A = np.c_[np.ones(H * W), col.ravel(), row.ravel()]
        ok = np.isfinite(cx.ravel()) & np.isfinite(cy.ravel())
        px, py = (np.linalg.lstsq(A[ok], c.ravel()[ok], rcond=None)[0] for c in (cx, cy))
        res = np.hypot((A @ px - cx.ravel())[ok], (A @ py - cy.ravel())[ok])
        fast, slow = np.array([px[1], -py[1]]), np.array([px[2], -py[2]])  # (x, y up) px per scan step
        ang = lambda v: float(np.degrees(np.arctan2(v[1], v[0])))
        out["scan%02d" % i] = dict(
            fast_px_per_step=float(np.hypot(*fast)), slow_px_per_step=float(np.hypot(*slow)),
            fast_deg=ang(fast), slow_deg=ang(slow),
            between_deg=float((ang(slow) - ang(fast) + 180) % 360 - 180),  # -90: slow axis is clockwise of fast, as in an image with rows down
            residual_px_median=float(np.median(res)),
        )
        o = out["scan%02d" % i]
        print("scan %d: fast %.3f px/step at %7.1f deg | slow %.3f px/step at %7.1f deg | slow - fast %6.1f deg | residual %.2f px"
              % (i, o["fast_px_per_step"], o["fast_deg"], o["slow_px_per_step"], o["slow_deg"], o["between_deg"], o["residual_px_median"]))
    json.dump(out, open(paths.out("scan_rotation.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
