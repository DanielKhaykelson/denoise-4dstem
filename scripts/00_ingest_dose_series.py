"""Ingest the dose series (beamDamage.hdf5 scan_01..scan_06) into scanNN_clean.h5 (step1_ingest, step_dose_ingest).

scan_01: centring radius and bright-field aperture measured from the scan; scans 02-06: held fixed at
23 / 25 px (measuring them per scan would make the centring dose dependent).  Existing outputs are skipped.

usage: python scripts/00_ingest_dose_series.py [--out DIR] [scan01 ...]   (default DIR: outputs/preprocessed)
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from denoise4dstem.config import DOSE_SCANS, load_paths
from denoise4dstem.ingest import ingest_dose_scan

FIXED = dict(r0=23.0, beam_r=25)

if __name__ == "__main__":
    P = load_paths()
    args = sys.argv[1:]
    out = Path(args[args.index("--out") + 1]) if "--out" in args else P.out("preprocessed", "x").parent
    scans = [a for a in args if a.startswith("scan")] or DOSE_SCANS
    out.mkdir(parents=True, exist_ok=True)
    for s in scans:
        dst = out / ("%s_clean.h5" % s)
        if dst.exists():
            print(dst, "exists, skipping")
            continue
        info = ingest_dose_scan(
            str(P.beamdamage_raw), "scan_" + s[4:], str(dst), **({} if s == "scan01" else FIXED)
        )
        print(
            s,
            {
                k: info[k]
                for k in (
                    "period",
                    "n_scan",
                    "n_flyback",
                    "fly_phase",
                    "f0",
                    "rows",
                    "cols",
                    "row_corr",
                    "flyback_in_kept",
                    "n_bad_frames",
                    "friedel_dy",
                    "friedel_dx",
                )
            },
            flush=True,
        )
