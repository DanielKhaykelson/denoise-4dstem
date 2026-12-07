"""Multislice (abTEM) diffraction of the two-layer wall at the three positions of the direction-map figure.

Runs in the environment of environment.yml (abTEM 1.0.9; --device cpu if there is no NVIDIA GPU):  python sim/abtem_two_layers.py [--n 6]

The specimen column is built from the same cellulose I-beta rods as sim/abtem_library.py (3.5 nm rods, occupancy
0.35, in-plane misalignment N(0, 8 deg), random roll about the fibril axis, axial disorder), 16 x 16 nm wide and
200 nm thick (57 rod cells; the section is about 200 nm), but as a STACK of two layers along the beam: the upper layer on top, the lower layer
below, each with its own fibril direction.  Unlike the library (one direction, pattern rotated afterwards) the atoms
of each layer are rotated, so the beam really passes through one layer and then the other.
  position 1  upper layer only            arcs at the azimuth measured there
  position 2  upper layer on lower layer  thickness split = measured share of the (200) intensity (upper 0.30)
  position 3  lower layer only
Arc azimuth alpha (row = cos, column = sin on the detector) <-> fibril axis at alpha - 90 deg from the detector rows.
The section thickness is about 200 nm (known); the split of it between the layers by intensity share is an assumption.
Patterns of --n independent columns are averaged (a probe covers many fibrils).
-> sim/abtem_two_layers.npz : patterns (3, 240, 240), rods of the first column of every position (for drawing)
"""
import argparse
import os
import time

import numpy as np

import abtem_library as al

HERE = os.path.dirname(os.path.abspath(__file__))
ROD, BOX, NZ, OCC, SD = 35.0, 160.0, 57, 0.35, 8.0  # 57 rod cells = 199.5 nm (section thickness about 200 nm)
POSITIONS = (  # name, ((arc azimuth, share of the thickness), ...) from the top of the column down
    ("upper layer", ((145.0, 1.0),)),
    ("both layers", ((154.0, 0.30), (54.0, 0.70))),
    ("lower layer", ((58.0, 1.0),)),
)


def build(seed, layers):
    """Column of stacked layers.  Returns atoms and the rod list (layer, y', z, in-plane angle, roll)."""
    from ase import Atoms

    rng = np.random.default_rng(seed)
    span = BOX * np.sqrt(2) + 10
    p_cell, sym_cell = al.crystal_block(rng, True, 2 * ROD, span + 20)
    ny = int(np.ceil(span / ROD))
    cuts = np.round(np.cumsum([0] + [s for _, s in layers]) * NZ).astype(int)
    P, Sy, rods = [], [], []
    for li, (alpha, _) in enumerate(layers):
        R = al.rot("z", alpha - 90.0)
        for iz in range(cuts[li], cuts[li + 1]):
            for iy in range(ny):
                if rng.random() > OCC:
                    continue
                roll, mis = rng.uniform(0, 360), rng.normal(0, SD)
                q = p_cell @ al.rot("x", roll).T
                q = q + rng.uniform(-ROD / 2, ROD / 2, 3)
                m = (np.abs(q[:, 0]) < span / 2) & (np.abs(q[:, 1]) < ROD / 2) & (np.abs(q[:, 2]) < ROD / 2)
                q = q[m] @ al.rot("z", mis).T
                yc = (iy + 0.5) * ROD - ny * ROD / 2
                q[:, 1] += yc
                q = q @ R.T  # the whole layer turned to its fibril direction
                q[:, 2] += (NZ - iz - 0.5) * ROD  # layer 0 at the top (beam enters there last or first: symmetric)
                k = (np.abs(q[:, 0]) < BOX / 2) & (np.abs(q[:, 1]) < BOX / 2)
                if k.any():
                    P.append(q[k])
                    Sy.append(sym_cell[m][k])
                    rods.append((li, yc, (NZ - iz - 0.5) * ROD, alpha - 90.0 + mis, roll))
    pos = np.vstack(P)
    pos[:, :2] += BOX / 2
    return Atoms(symbols=list(np.concatenate(Sy)), positions=pos, cell=[BOX, BOX, NZ * ROD], pbc=True), np.array(rods)


def main():
    global SD
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--gpts", type=int, default=384)
    ap.add_argument("--device", default="gpu")
    ap.add_argument("--sd", type=float, default=SD, help="in-plane spread of the rod axes, deg (standard deviation)")
    a = ap.parse_args()
    SD = a.sd
    fn = os.path.join(HERE, "abtem_two_layers.npz" if a.sd == 8.0 else "abtem_two_layers_sd%d.npz" % round(a.sd))
    t0, pats, rods = time.time(), [], {}
    for pi, (name, layers) in enumerate(POSITIONS):
        acc = 0
        for s in range(a.n):
            atoms, r = build(2000 + 100 * pi + s, layers)
            D, rd = al.to_detector(al.exit_intensity(atoms, a.gpts, a.device), BOX)
            acc = acc + D
            if s == 0:
                rods["rods_%d" % pi] = r
            print("%s %d/%d  %d atoms  %d rods  %.0f s" % (name, s + 1, a.n, len(atoms), len(r), time.time() - t0), flush=True)
        pats.append(acc / a.n)
        np.savez(fn, patterns=np.stack(pats), names=np.array([p[0] for p in POSITIONS[: pi + 1]]), n=a.n, box_A=BOX,
                 thickness_A=NZ * ROD, rod_A=ROD, occupancy=OCC, axis_sd_deg=SD, **rods)
    print("wrote", fn)


if __name__ == "__main__":
    main()
