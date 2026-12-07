"""Multislice (abTEM) diffraction of ONE fibril layer, 200 nm thick, at increasing disorder.

Runs in the environment of environment.yml (abTEM 1.0.9; --device cpu if there is no NVIDIA GPU):  python sim/abtem_disorder.py [--n 6]

Same column as sim/abtem_two_layers.py (cellulose I-beta rods 3.5 nm across, occupancy 0.35, 16 x 16 nm box, 57 rod
cells = 200 nm, arcs at azimuth 58 deg as in the lower layer), with the disorder switched on step by step:
  crystal   every rod with the same turn about its axis ((200) planes edge-on), no misalignment, no axial disorder
  sd 0      rods turned at random about their axis, axial disorder, no misalignment
  sd 4, 8, 16, 24   the same, rod axes misaligned in the plane by N(0, sd) degrees
(sd 8 is the setting of the two-layer model.)  Patterns of --n independent columns are averaged.
-> sim/abtem_disorder.npz : patterns (cases, 240, 240), names
"""
import argparse
import os
import time

import numpy as np

import abtem_library as al

HERE = os.path.dirname(os.path.abspath(__file__))
ROD, BOX, NZ, OCC, ALPHA = 35.0, 160.0, 57, 0.35, 58.0
CASES = (("crystal", None), ("sd 0", 0.0), ("sd 4", 4.0), ("sd 8", 8.0), ("sd 16", 16.0), ("sd 24", 24.0))
ROLL_CRYSTAL = 90.0  # turn about the fibril axis that puts the (200) planes edge-on (checked on the output)


def build(seed, sd):
    from ase import Atoms

    rng = np.random.default_rng(seed)
    crystal = sd is None
    span = BOX * np.sqrt(2) + 10
    p_cell, sym_cell = al.crystal_block(rng, not crystal, 2 * ROD, span + 20)
    ny = int(np.ceil(span / ROD))
    R = al.rot("z", ALPHA - 90.0)
    P, Sy = [], []
    for iz in range(NZ):
        for iy in range(ny):
            if rng.random() > OCC:
                continue
            roll = ROLL_CRYSTAL if crystal else rng.uniform(0, 360)
            mis = 0.0 if crystal or sd == 0 else rng.normal(0, sd)
            q = p_cell @ al.rot("x", roll).T
            q = q + (0.0 if crystal else rng.uniform(-ROD / 2, ROD / 2, 3))
            m = (np.abs(q[:, 0]) < span / 2) & (np.abs(q[:, 1]) < ROD / 2) & (np.abs(q[:, 2]) < ROD / 2)
            q = q[m] @ al.rot("z", mis).T
            q[:, 1] += (iy + 0.5) * ROD - ny * ROD / 2
            q = q @ R.T
            q[:, 2] += (NZ - iz - 0.5) * ROD
            k = (np.abs(q[:, 0]) < BOX / 2) & (np.abs(q[:, 1]) < BOX / 2)
            if k.any():
                P.append(q[k])
                Sy.append(sym_cell[m][k])
    pos = np.vstack(P)
    pos[:, :2] += BOX / 2
    return Atoms(symbols=list(np.concatenate(Sy)), positions=pos, cell=[BOX, BOX, NZ * ROD], pbc=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=6)
    ap.add_argument("--gpts", type=int, default=384)
    ap.add_argument("--device", default="gpu")
    a = ap.parse_args()
    fn = os.path.join(HERE, "abtem_disorder.npz")
    t0, pats = time.time(), []
    for ci, (name, sd) in enumerate(CASES):
        acc = 0
        for s in range(a.n):
            atoms = build(3000 + 100 * ci + s, sd)
            D, _ = al.to_detector(al.exit_intensity(atoms, a.gpts, a.device), BOX)
            acc = acc + D
            print("%s %d/%d  %d atoms  %.0f s" % (name, s + 1, a.n, len(atoms), time.time() - t0), flush=True)
        pats.append(acc / a.n)
        np.savez(fn, patterns=np.stack(pats), names=np.array([c[0] for c in CASES[: ci + 1]]), n=a.n, box_A=BOX, thickness_A=NZ * ROD)
    print("wrote", fn)


if __name__ == "__main__":
    main()
