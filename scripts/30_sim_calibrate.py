"""Set the simulation's signal scale KAPPA: flattening + Gaussian sigma 3 should detect the (200) arc in ~70 % of
crystalline frames at dose 1 (1 % false alarms on the amorphous frames), close to scan 1 (69 % of all frames).
-> sim/kappa.json
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from denoise4dstem import sim
from denoise4dstem.noise import flatten
from denoise4dstem.simeval import Scorer, truth_dict

TARGET = 0.70
_RB = Path(__file__).resolve().parents[1] / "outputs" / "real_benchmark.json"
if (
    "--from-real" in sys.argv
):  # match scan 1 under the current unroll: its flattened sigma-3 (200) detection + 0.01
    TARGET = json.load(open(_RB))["scan01"]["Flattened|3"]["det200"] + 0.01


def main() -> None:
    sp, L = sim.specimen(), sim.load_library()
    sc = Scorer(sim.NR, sim.NTH)
    sig1, bg = sim.truth_polar(sp, L, kappa=1.0)
    rec = {}
    for kappa in (1e4, 2e4, 4e4, 8e4, 1.6e5):
        d = sim.realise(sp, L, 1.0, seed=1, kappa=kappa)
        F, nA, nB = flatten(d["A"] + d["B"]), flatten(d["A"]), flatten(d["B"])
        r = sc.score(F, nA, nB, 3.0, truth_dict(sp, kappa * sig1, bg, 1.0, sc))
        rec[kappa] = r["200"]["recall_frame"]
        print(
            "kappa %.0e  det200 %.3f  det110 %.3f  orient %.1f"
            % (kappa, rec[kappa], r["110"]["recall_frame"], r["orient"]["median"]),
            flush=True,
        )
    k = np.array(sorted(rec))
    v = np.array([rec[x] for x in k])
    kappa = float(np.exp(np.interp(TARGET, v, np.log(k))))
    json.dump(
        dict(kappa=kappa, target=TARGET, grid={str(a): b for a, b in rec.items()}),
        open(sim.KAPPA_FILE, "w"),
        indent=1,
    )
    print("kappa", kappa)


if __name__ == "__main__":
    main()
