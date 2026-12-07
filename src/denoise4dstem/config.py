"""Paths and the dataset registry.

Paths come from a JSON file: ``$DENOISE4DSTEM_CONFIG`` if set, else ``config/paths.json`` in the
current directory or in the repository root.  Relative paths in that file are resolved
against the repository root (the parent of ``config/``).  No data path is hard-coded here.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Tuple

REPO = Path(__file__).resolve().parents[2]

# detector / preprocessing constants shared by the dose series (beamDamage.hdf5)
CROP = 120  # half-width (px) of the crop around the reference centre
REF_CENTRE = (276.0, 249.0)  # reference pattern centre after quad correction (y, x), px
SEAM_INDEX = 257  # detector row/column of the chip seam after quad correction
SEAM_HALF_WIDTH = 3  # px either side of SEAM_INDEX inpainted on the fly
R200_LEGACY = 64.6  # (200) radius used by step117/150 (from step48); see README Notes

CAL_SCAN = 0.0383  # nm^-1 per px, dose series: gold cross-grating at the same nominal settings
# (scripts/52_gold_calibration.py); only scale bars use it.  (200) at 64.1 px = 0.407 nm
CAL_CELL2 = 0.04418084  # nm^-1 per px, cell2 (from the acquisition file)
STEP_SCAN_NM = 50.0
STEP_CELL2_NM = 175.0


@dataclass(frozen=True)
class Dataset:
    """One scan: polar grid, scan shape, ring radii (px) and the empty (null) ring (px)."""

    name: str
    kind: str  # "dose" (scanNN_clean.h5) or "cell2" (tilt series)
    source: str  # file stem
    rmin: float
    nr: int
    nth: int
    H: int
    W: int
    r110: float
    r200: float
    null: Tuple[float, float]
    cal: float
    step_nm: float
    split_stride: int = 1  # cell2: binomial halves exist for every 4th scan row
    tilt: float = 0.0
    c2_radii: Dict[str, float] = field(default_factory=dict)  # cell2 tilt maps (step175)


def _dose(i: int) -> Dataset:
    first = i == 1
    return Dataset(
        name="scan%02d" % i,
        kind="dose",
        source="scan%02d_clean" % i,
        rmin=36,
        nr=68,
        nth=180,
        H=50,
        W=48 if i <= 4 else 49,
        r110=46.0 if first else 44.0,
        r200=64.0 if first else 63.0,
        null=(74, 90),
        cal=CAL_SCAN,
        step_nm=STEP_SCAN_NM,
    )


_R200_D = (10.0 / 3.873) / CAL_CELL2  # step175: (200) radius from d(200), px
_TILTS = {
    "m30": ("cell2_00_-30.0deg", -30),
    "m20": ("cell2_01_-20.0deg", -20),
    "m10": ("cell2_02_-10.0deg", -10),
    "p0": ("cell2_03_+0.0deg", 0),
    "p10": ("cell2_04_+10.0deg", 10),
    "p20": ("cell2_05_+20.0deg", 20),
}


def _cell2(tag: str) -> Dataset:
    src, alpha = _TILTS[tag]
    return Dataset(
        name="cell2_" + tag,
        kind="cell2",
        source=src,
        rmin=25,
        nr=105,
        nth=192,
        H=100,
        W=112,
        r110=42.5,
        r200=59.5,
        null=(67, 80),
        cal=CAL_CELL2,
        step_nm=STEP_CELL2_NM,
        split_stride=4,
        tilt=float(alpha),
        c2_radii={"110": _R200_D / 1.37, "200": _R200_D},
    )


DATASETS: Dict[str, Dataset] = {
    d.name: d for d in [_dose(i) for i in range(1, 7)] + [_cell2(t) for t in _TILTS]
}
DATASETS["cell2"] = DATASETS["cell2_p0"]
DOSE_SCANS = ["scan%02d" % i for i in range(1, 7)]
TILTS = ["cell2_" + t for t in _TILTS]


def dataset(name: str) -> Dataset:
    """Registry lookup; ``cell2`` is the 0 deg tilt."""
    return DATASETS[name]


class Paths:
    """Resolved data locations (see config/paths.example.json)."""

    KEYS = (
        "beamdamage_raw",
        "cell2_raw_dir",
        "dose_preprocessed_dir",
        "cell2_preprocessed_dir",
        "align3d",
        "output_dir",
    )

    def __init__(self, cfg: Dict[str, str], root: Path):
        missing = [k for k in self.KEYS if k not in cfg]
        if missing:
            raise KeyError("config is missing %s" % missing)
        for k in self.KEYS:
            p = Path(os.path.expandvars(cfg[k]))
            setattr(self, k, p if p.is_absolute() else (root / p).resolve())

    def out(self, *parts: str) -> Path:
        """A path under the output directory (parent created)."""
        p = Path(self.output_dir, *parts)
        p.parent.mkdir(parents=True, exist_ok=True)
        return p

    def clean_h5(self, ds: Dataset) -> Path:
        """Preprocessed HDF5 file of a dose-series scan."""
        return Path(self.dose_preprocessed_dir, ds.source + ".h5")

    def cell2_polar(self, ds: Dataset) -> Path:
        """Polar stack of one cell2 tilt."""
        return Path(self.cell2_preprocessed_dir, ds.source + "_polar.npz")

    def cell2_split(self, ds: Dataset) -> Path:
        """Binomial halves of every 4th scan row of one cell2 tilt."""
        return Path(self.cell2_preprocessed_dir, ds.source + "_split4.npy")

    def cell2_raw(self, ds: Dataset) -> Path:
        """Raw HDF5 file of one cell2 tilt."""
        return Path(self.cell2_raw_dir, ds.source + ".hdf5")


def load_paths(path: str | None = None) -> Paths:
    """Read the path config (argument, $DENOISE4DSTEM_CONFIG, ./config/paths.json, <repo>/config/paths.json)."""
    cands = [
        path,
        os.environ.get("DENOISE4DSTEM_CONFIG"),
        os.environ.get("LD4DSTEM_CONFIG"),  # old name
        Path.cwd() / "config" / "paths.json",
        REPO / "config" / "paths.json",
    ]
    for c in cands:
        if c and Path(c).is_file():
            c = Path(c).resolve()
            return Paths(json.loads(c.read_text()), c.parent.parent)
    raise FileNotFoundError(
        "no config: copy config/paths.example.json to config/paths.json or set DENOISE4DSTEM_CONFIG"
    )
