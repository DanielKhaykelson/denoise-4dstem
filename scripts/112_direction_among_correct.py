"""Two numbers for the text.
A. Direction error of standard peak finding among CORRECT detections only: positions where the two brightest peaks are
   the correct pair (within 10 deg of the reference, as in 93 / 106) in scan 1 AND in scan 2; median |scan 1 - scan 2|.
   (106 reports the median over all positions with a pair in both scans, right or wrong.)
B. Width of the band where single blind-patch patterns show both layers (84_direction_and_interface.py): positions per
   scan column, and the 10-90 % width of the transition of the upper-layer share.
-> outputs/direction_among_correct.json        usage: python scripts/112_direction_among_correct.py
"""

import importlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import numpy as np

from denoise4dstem.config import STEP_SCAN_NM, load_paths

H, W = 50, 48
OUT = ROOT / "outputs" / "py4dstem" / "match"
dd = lambda a, b: np.abs((a - b + 90) % 180 - 90)


def main() -> None:
    p93 = importlib.import_module("93_fig_py4dstem_series")
    paths = load_paths()
    root = OUT.parent
    cen = np.load(root / "mask.npy").shape[-1] / 2
    z = np.nan_to_num(np.exp(2j * np.deg2rad(p93.pairs(np.load(root / "series" / "peaks_scan01_Flattened.npz"), cen))))
    pad = np.pad(z, 2, mode="constant")
    ref = np.degrees(np.angle(sum(pad[i : i + H, j : j + W] for i in range(5) for j in range(5)) - z)) / 2 % 180
    res = {}
    for name, tag in (("standard", "std"), ("blind patch", "patch")):
        d1, d2 = (p93.pairs(np.load(OUT / ("peaks_%s_%s_N1.npz" % (s, tag))), cen) for s in ("scan01", "scan02"))
        ok = np.load(OUT / ("scan01_%s_N1_ok.npy" % tag)) & np.load(OUT / ("scan02_%s_N1_ok.npy" % tag))
        pair = ok & np.isfinite(d1) & np.isfinite(d2)
        good = pair & (dd(d1, ref) <= 10) & (dd(d2, ref) <= 10)
        good1 = pair & (dd(d1, ref) <= 10)
        res[name] = dict(
            all_pairs_deg=float(np.median(dd(d1, d2)[pair])),
            n_pairs=int(pair.sum()),
            correct_scan1_deg=float(np.median(dd(d1, d2)[good1])),
            n_correct_scan1=int(good1.sum()),
            correct_both_deg=float(np.median(dd(d1, d2)[good])),
            n_correct_both=int(good.sum()),
            vs_reference_deg=float(np.median(dd(d1, ref)[ok & (dd(d1, ref) <= 10)])),
        )
        print(name, {k: round(v, 2) for k, v in res[name].items()})

    I = np.load(paths.out("direction_interface.npz"))
    J = json.load(open(paths.out("direction_interface.json")))
    both = I["scan01|Blind_patch|both"]
    per_col = both.sum(0)
    res["band"] = dict(
        n=int(both.sum()),
        positions_per_column_mean=float(per_col.mean()),
        positions_per_column_median=float(np.median(per_col)),
        width_nm_mean=float(per_col.mean() * STEP_SCAN_NM),
        columns_with_band=int((per_col > 0).sum()),
        transition_1090_rows=J["interface|blind patch"]["width_1090_scan1"],
        transition_1090_nm=J["interface|blind patch"]["width_1090_scan1"] * STEP_SCAN_NM,
        n_scan2=J["interface|blind patch"]["both2"],
        n_common=J["interface|blind patch"]["both_common"],
    )
    print("band", {k: round(v, 2) for k, v in res["band"].items()})
    json.dump(res, open(paths.out("direction_among_correct.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
