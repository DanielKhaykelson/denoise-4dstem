"""The blind-patch network (56: larger network, 7x3 patch, rotated-frame fill, single frame) on every scan of the real
dose series, saved under the method name "Blind patch" next to the other methods so that 54 / 45 score it.
-> outputs/real_full/<scan>_Blind_patch.npz          usage: python scripts/59_blind_patch_real.py [--patch 7x3]
"""

import importlib
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))
import numpy as np

from denoise4dstem.benchmark import kfold
from denoise4dstem.config import DOSE_SCANS, dataset, load_paths
from denoise4dstem.data import load_halves
from denoise4dstem.n2n import BigNet
from denoise4dstem.noise import flatten

m56 = importlib.import_module("56_cs_candidates")


def main() -> None:
    a = sys.argv
    t0 = time.time()
    paths = load_paths()
    patch = a[a.index("--patch") + 1] if "--patch" in a else "7x3"
    hr, ht = [(int(x) - 1) // 2 for x in patch.split("x")]
    iso = lambda v: (v - np.median(v, -1, keepdims=True)).astype(np.float32)
    for scan in DOSE_SCANS:
        fn = paths.out("real_full", "%s_Blind_patch.npz" % scan)
        old = paths.out("real_full", "%s_big_blind_patch_v3_%s.npz" % (scan, patch))
        if fn.exists():
            continue
        if old.exists():  # scans 1 and 2 were made by 57 with the same settings
            shutil.copy(old, fn)
            print(scan, "copied", flush=True)
            continue
        ds = dataset(scan)
        A, B = load_halves(paths, ds)
        trip = {"X": flatten(A + B), "A": flatten(A), "B": flatten(B)}
        o = kfold(
            len(A), ds.W, lambda tr, f: m56.train_patch(trip["X"][tr], hr, ht, seed=f, net_fn=BigNet), trip
        )
        np.savez(
            fn,
            X=iso(o["X"]).astype(np.float16),
            XA=iso(o["A"]).astype(np.float16),
            XB=iso(o["B"]).astype(np.float16),
        )
        print(scan, "done (%.1f min)" % ((time.time() - t0) / 60), flush=True)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    main()
