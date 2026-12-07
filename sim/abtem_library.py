"""Multislice (abTEM) library of noiseless cellulose I-beta diffraction patterns for the simulation benchmark.

Runs in the environment of environment.yml (abTEM 1.0.9; --device cpu if there is no NVIDIA GPU):
    python sim/abtem_library.py [--n 32] [--test]

Specimen column (one probe position), beam along z, 300 kV plane wave, slices 2 A, Kirkland potentials:
  * a 100 nm thick, 16 x 16 nm column; its (y, z) cross-section is tiled by 3.5 nm cells and each cell holds a
    cellulose I-beta rod (CIF: COD 4114994) with probability 0.35 (the crystalline fraction), otherwise vacuum;
  * every rod: fibre axis (crystallographic c) in the image plane along x, tipped by its own in-plane angle
    N(0, 8 deg) (fibril misalignment inside one probe), rolled about its axis by a uniform random psi, and given a
    random sub-rod offset so neighbours are out of register;
  * AXIAL DISORDER (default): every c repeat (one cellobiose) of every chain is cyclically shifted along the
    fibre axis, inside its own repeat, by its own uniform random fraction of c.  The projection along z (hence the
    equatorial plane of reciprocal space) is unchanged, so the (1-10), (110) and (200) reflections are exactly
    those of the crystal, while every l != 0 reflection (102, 012, 004, ...) and every layer line loses its
    coherence between chains and along the chain and becomes diffuse.  This is what the scan data show: only the (1-10)/(110) and (200) arcs are observed; the full CIF
    crystal (--ordered, kept for the SI comparison) produces many reflections that the data do not have.
The exit-wave intensity is resampled onto the scan detector grid (1 px = 2.584/64 nm^-1, 240 x 240, centre at
(120, 120), the same frame as the polar unroll) and convolved with the probe disc (0.26 mrad -> 3.3 px radius:
the measured direct-beam size; incoherent approximation).  The amorphous matrix and the inelastic background are
NOT simulated here: sim/make_sim.py adds the measured scan-01 radial background.
-> sim/abtem_library.npz : patterns (n, 240, 240) float32, normalised to the incident intensity (sum over the
   full exit-wave pattern = 1), plus metadata.  --ordered -> sim/abtem_library_ordered.npz
"""
import argparse
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))


def _cuda_wheels():
    """Windows: make the CUDA 11 libraries of the nvidia-*-cu11 wheels visible to CuPy (GPU multislice).

    The wheels put their DLLs in site-packages/nvidia/*/bin, which Windows does not search, and the run-time compiler
    (nvrtc) looks for its companion DLL through CUDA_PATH, which may point at another CUDA version of the machine.
    Without this, CuPy imports and then fails at the first kernel with "failed to load nvrtc64_112_0.dll"."""
    import sys
    import sysconfig

    if sys.platform != "win32":
        return
    root = os.path.join(sysconfig.get_paths()["purelib"], "nvidia")
    if not os.path.isdir(root):
        return
    for pkg in sorted(os.listdir(root)):
        d = os.path.join(root, pkg, "bin")
        if os.path.isdir(d):
            os.add_dll_directory(d)
            os.environ["PATH"] = d + os.pathsep + os.environ.get("PATH", "")
    if os.path.isfile(os.path.join(root, "cuda_nvrtc", "bin", "nvrtc-builtins64_118.dll")):
        os.environ["CUDA_PATH"] = os.path.join(root, "cuda_nvrtc")


_cuda_wheels()
CIF = os.path.join(HERE, "cellulose_Ibeta_COD4114994.cif")  # Crystallography Open Database entry 4114994
CAL = 2.584 / 64.0 / 10.0          # A^-1 per detector px (dose series)
S, C0 = 240, 120                   # detector crop and centre (px)
KV, CONV_MRAD = 300.0, 0.26


def rot(axis, deg):
    a = np.deg2rad(deg); c, s = np.cos(a), np.sin(a)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def crystal_block(rng, disorder, need_ab, need_c):
    """Repeated I-beta block, c along z, centred; with axial disorder every chain is shifted along z."""
    from ase.io import read
    base = read(CIF)
    cp = base.cell.cellpar(); reps = tuple(int(np.ceil(nd / cp[k])) + 1 for k, nd in enumerate((need_ab, need_ab, need_c)))
    big = base.repeat(reps); p = big.get_positions(); sym = np.array(big.get_chemical_symbols())
    if disorder:
        f = p @ np.linalg.inv(base.cell.array)                       # fractional coords of the base cell
        centre = ((f[:, 0] % 1) > .25) & ((f[:, 0] % 1) < .75)        # chain at (1/2, 1/2) vs at the corner
        ia = np.where(centre, np.floor(f[:, 0]), np.round(f[:, 0])).astype(int)
        ib = np.where(centre, np.floor(f[:, 1]), np.round(f[:, 1])).astype(int)
        slot = np.floor(f[:, 2]).astype(int)                          # one c repeat (cellobiose) of the chain
        key = ((ia * 1000 + ib) * 2 + centre) * 1000 + slot
        _, inv = np.unique(key, return_inverse=True)
        u = rng.uniform(0, 1, inv.max() + 1)[inv]                     # cyclic shift of that repeat inside its slot
        p = p + np.outer(((f[:, 2] - slot + u) % 1) - (f[:, 2] - slot), base.cell.array[2])
    p = p - p.mean(0)
    return p @ rot("y", 90.0).T, sym                                  # fibre axis -> x, beam z


def build_column(seed, disorder=True, box_A=160.0, thick_A=1000.0, rod_A=35.0, occ=0.35, axis_sd=8.0):
    from ase import Atoms
    rng = np.random.default_rng(seed)
    build = box_A * np.sqrt(2) + 10
    p_cell, sym_cell = crystal_block(rng, disorder, 2 * rod_A, build + 20)
    ny, nz = int(np.ceil(box_A / rod_A)), int(np.ceil(thick_A / rod_A))
    P, Sy, n_rod = [], [], 0
    for iy in range(ny):
        for iz in range(nz):
            if rng.random() > occ:
                continue
            q = p_cell @ rot("x", rng.uniform(0, 360)).T             # roll about the fibre axis
            q = q + rng.uniform(-rod_A / 2, rod_A / 2, 3)
            m = (np.abs(q[:, 0]) < build / 2) & (np.abs(q[:, 1]) < rod_A / 2) & (np.abs(q[:, 2]) < rod_A / 2)
            q = q[m] @ rot("z", rng.normal(0, axis_sd)).T                 # in-plane misalignment of this rod
            q[:, 1] += (iy + .5) * rod_A - box_A / 2; q[:, 2] += (iz + .5) * rod_A
            k = (np.abs(q[:, 0]) < box_A / 2) & (np.abs(q[:, 1]) < box_A / 2)
            P.append(q[k]); Sy.append(sym_cell[m][k]); n_rod += 1
    pos = np.vstack(P); pos[:, :2] += box_A / 2
    return Atoms(symbols=list(np.concatenate(Sy)), positions=pos, cell=[box_A, box_A, nz * rod_A], pbc=True), n_rod


def exit_intensity(atoms, gpts, device):
    from abtem import PlaneWave, Potential
    pot = Potential(atoms, gpts=gpts, slice_thickness=2.0, projection="infinite", parametrization="kirkland", device=device)
    w = PlaneWave(energy=KV * 1e3, device=device).multislice(pot)
    w = w.compute() if hasattr(w, "compute") else w
    psi = w.array; psi = psi.get() if hasattr(psi, "get") else np.asarray(psi)
    I = np.fft.fftshift(np.abs(np.fft.fft2(np.squeeze(psi))) ** 2)
    return I / I.sum()


def to_detector(I, box_A):
    """Exit-wave intensity (fftshifted, dq = 1/box) -> detector grid (CAL per px), probe-disc convolved."""
    from scipy.ndimage import map_coordinates
    from scipy.signal import fftconvolve
    N = I.shape[0]; dq = 1.0 / box_A
    yy, xx = np.mgrid[:S, :S] - C0
    D = map_coordinates(I, [N // 2 + yy * CAL / dq, N // 2 + xx * CAL / dq], order=1) * (CAL / dq) ** 2
    lam = 12.398 / np.sqrt(KV * (2 * 511.0 + KV))                    # A
    rd = CONV_MRAD * 1e-3 / lam / CAL                                 # disc radius, px
    k = (np.hypot(*(np.mgrid[-8:9, -8:9])) <= rd).astype(float)
    return fftconvolve(D, k / k.sum(), mode="same").astype(np.float32), rd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=32); ap.add_argument("--ordered", action="store_true")
    ap.add_argument("--test", action="store_true"); ap.add_argument("--gpts", type=int, default=384)
    ap.add_argument("--device", default="gpu")
    a = ap.parse_args()
    box, n = 160.0, (1 if a.test else a.n)
    fn = os.path.join(HERE, "abtem_library%s%s.npz" % ("_ordered" if a.ordered else "", "_test" if a.test else ""))
    pats, nrods, t0 = [], [], time.time()
    for s in range(n):
        atoms, nr = build_column(1000 + s, disorder=not a.ordered, box_A=box, thick_A=300.0 if a.test else 1000.0)
        D, rd = to_detector(exit_intensity(atoms, a.gpts, a.device), box)
        pats.append(D); nrods.append(nr)
        print("%d/%d  %d atoms  %d rods  %.0f s" % (s + 1, n, len(atoms), nr, time.time() - t0), flush=True)
        np.savez(fn, patterns=np.stack(pats), n_rods=np.array(nrods), cal_A=CAL, centre=C0, kV=KV, conv_mrad=CONV_MRAD,
                 disc_px=rd, box_A=box, thickness_nm=30.0 if a.test else 100.0, rod_nm=3.5, occupancy=0.35, axis_sd_deg=8.0,
                 axial_disorder=not a.ordered, gpts=a.gpts)
    print("wrote", fn)


if __name__ == "__main__":
    main()
