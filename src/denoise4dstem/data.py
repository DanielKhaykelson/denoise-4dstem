"""Loading the binomial halves of a dataset and the cached denoising outputs."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np

from .config import Dataset, Paths
from .noise import DoseFile


def load_halves(paths: Paths, ds: Dataset, seed: int = 0) -> Tuple[np.ndarray, np.ndarray]:
    """Raw polar binomial halves (A, B), float32 (n, nr, nth).

    Dose series: split-then-polar of every frame (seed 0).  cell2: the precomputed every-4th-row
    split (``<tilt>_split4.npy``, made by scripts/01_preprocess_cell2.py)."""
    if ds.kind == "dose":
        return DoseFile(paths.clean_h5(ds), ds).split_then_polar(seed)
    P = np.load(paths.cell2_split(ds))
    return P[0], P[1]


def load_full_polar(paths: Paths, ds: Dataset) -> np.ndarray:
    """Full-field raw polar counts float32 (n, nr, nth)."""
    if ds.kind == "dose":
        return DoseFile(paths.clean_h5(ds), ds).polar_all()
    return np.load(paths.cell2_polar(ds))["polar"].astype(np.float32).reshape(ds.H * ds.W, ds.nr, ds.nth)


def denoised_path(paths: Paths, ds: Dataset) -> Path:
    """Where the cached denoised stack of a data set is stored."""
    return paths.out("denoised", ds.name + ".npz")


def load_denoised(paths: Paths, ds: Dataset) -> Dict[str, np.ndarray]:
    """Cached arrays of scripts/10_denoise.py; float16 stacks are returned as float32."""
    z = np.load(denoised_path(paths, ds))
    return {k: (z[k].astype(np.float32) if z[k].dtype == np.float16 else z[k]) for k in z.files}
