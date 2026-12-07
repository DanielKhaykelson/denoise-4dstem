"""Does your detector share charge?  Test this before training Noise2Noise on binomial halves.

Binomial N2N splits every integer count into two halves.  If each electron gives exactly one count, the halves are
independent and N2N works as advertised.  If one electron spreads its charge over several pixels (charge sharing,
common on hybrid-pixel detectors), its counts land in BOTH halves, the halves become correlated once pixels are
binned or interpolated, and N2N learns part of the noise.  In our simulation a half-correlation of 0.3 removed most
of N2N's orientation gain.

Usage (just give the path):
    python tools/charge_sharing.py  my_scan.h5                       # picks the largest 3D/4D dataset
    python tools/charge_sharing.py  my_scan.h5 --key frames          # or name it
    python tools/charge_sharing.py  my_scan.h5::scan_01              # same, inline
    python tools/charge_sharing.py  my_scan.npy --frames 2000 --out results/
The data must be raw integer counts, shape (n, H, W) or (ny, nx, H, W), in scan order.

What it measures (all on deviations from the scan's mean pattern, so the diffraction pattern itself cancels):
  pixel correlation  corr(k_i(p), k_i(p+1))  minus the same between frame i and the next frame i+1 (control: similar
                     signal, no shared electrons).  ~0 for a counting detector.
  half correlation   corr(A_i, B_i) of the two binomial halves after b x b binning, minus the control
                     corr(A_i, B_{i+1}), for b = 1, 2, 4, 8.  b = 1 is ~0 for every detector (each count goes to one
                     half); charge sharing shows up as b grows.  Counts per electron implied: F = (1+rho)/(1-rho).
Outputs: a printed verdict, <out>/charge_sharing.json and <out>/charge_sharing.png.
"""

import argparse
import json
from pathlib import Path

import numpy as np

BINS = (1, 2, 4, 8)


# ----------------------------------------------------------------------------------------------- loading
def open_frames(spec, key=None):
    """Return an (n, H, W) array-like (h5py dataset or memory-mapped numpy) from 'file[::key]'."""
    if "::" in str(spec):
        spec, key = str(spec).split("::", 1)
    p = Path(spec)
    if p.suffix in (".npy",):
        a = np.load(p, mmap_mode="r")
    elif p.suffix == ".npz":
        z = np.load(p)
        a = z[key or max(z.files, key=lambda k: z[k].size)]
    else:
        import h5py

        f = h5py.File(p, "r")
        if key is None:
            found = []
            f.visititems(lambda n, o: found.append(n) if hasattr(o, "shape") and o.ndim >= 3 else None)
            if not found:
                raise SystemExit("no 3D/4D dataset in %s" % p)
            key = max(found, key=lambda n: f[n].size)
            print("using dataset '%s' %s" % (key, f[key].shape))
        a = f[key]
    if a.ndim == 4:
        a = np.asarray(a).reshape(-1, *a.shape[2:]) if not hasattr(a, "id") else _Flat4D(a)
    if a.ndim != 3:
        raise SystemExit("expected (n, H, W) or (ny, nx, H, W), got %s" % (a.shape,))
    return a


class _Flat4D:
    """(ny, nx, H, W) h5py dataset viewed as (ny*nx, H, W) without loading it."""

    def __init__(self, d):
        self.d, self.ndim = d, 3
        self.shape = (d.shape[0] * d.shape[1],) + d.shape[2:]
        self.dtype = d.dtype

    def __getitem__(self, i):
        if isinstance(i, slice) or np.ndim(i):  # several frames: one read per frame, in the order asked
            return np.stack([self[int(k)] for k in np.arange(self.shape[0])[i]])
        return self.d[i // self.d.shape[1], i % self.d.shape[1]]

    def __len__(self):
        return self.shape[0]


def frame(a, i):
    x = np.asarray(a[i])
    if not np.issubdtype(x.dtype, np.integer):
        if not np.allclose(x, np.round(x)):
            raise SystemExit(
                "frame %d is not integer counts: binomial splitting (and this test) needs raw counts" % i
            )
        x = np.round(x)
    return x.astype(np.int64)


def binsum(x, b):
    if b == 1:
        return x
    H, W = (x.shape[0] // b) * b, (x.shape[1] // b) * b
    return x[:H, :W].reshape(H // b, b, W // b, b).sum((1, 3))


# ----------------------------------------------------------------------------------------------- statistics
class Corr:
    """Pooled Pearson correlation accumulated over many arrays."""

    def __init__(self):
        self.s = np.zeros(6)

    def add(self, x, y):
        self.s += [x.size, x.sum(), y.sum(), (x * x).sum(), (y * y).sum(), (x * y).sum()]

    def value(self):
        n, sx, sy, sxx, syy, sxy = self.s
        return float(
            (sxy / n - sx * sy / n**2) / np.sqrt((sxx / n - (sx / n) ** 2) * (syy / n - (sy / n) ** 2))
        )


def measure(a, n_frames=1000, seed=0, log=print):
    rng = np.random.default_rng(seed)
    n = a.shape[0]
    starts = np.unique(np.linspace(0, n - 2, min(n_frames, n - 1)).astype(int))
    # pass 1: mean pattern and valid pixels (exclude dead/gap pixels and hot pixels)
    m = np.zeros(a.shape[1:])
    for i in starts:
        m += frame(a, i)
    m /= len(starts)
    pos = m[m > 0]
    valid = (m > 0) & (
        m < 20 * np.median(pos)
    )  # excludes the bright-field disc: its frame-to-frame changes would dominate
    pos = m[valid]
    log(
        "%d frame pairs, %.3f counts/pixel on average, %.1f%% pixels valid"
        % (len(starts), pos.mean(), 100 * valid.mean())
    )
    vb = {b: binsum(valid.astype(int), b) == b * b for b in BINS}
    mb = {b: binsum(m, b) for b in BINS}
    pix_same, pix_ctrl = Corr(), Corr()
    half_same = {b: Corr() for b in BINS}
    half_ctrl = {b: Corr() for b in BINS}
    sq = np.sqrt(np.maximum(m, 1e-9))
    sqb = {b: np.sqrt(np.maximum(mb[b], 1e-9)) for b in BINS}
    vx = valid[:, 1:] & valid[:, :-1]
    vy = valid[1:] & valid[:-1]
    for i in starts:
        k0, k1 = frame(a, i), frame(a, i + 1)
        r0, r1 = (k0 - m) / sq, (k1 - m) / sq  # standardised: every pixel weighs the same
        pix_same.add(r0[:, :-1][vx], r0[:, 1:][vx])
        pix_same.add(r0[:-1][vy], r0[1:][vy])
        pix_ctrl.add(r0[:, :-1][vx], r1[:, 1:][vx])
        pix_ctrl.add(r0[:-1][vy], r1[1:][vy])
        A0 = rng.binomial(k0, 0.5)
        B0 = k0 - A0
        A1 = rng.binomial(k1, 0.5)
        B1 = k1 - A1
        for b in BINS:
            v, h = vb[b], mb[b] / 2
            a0, b0, b1 = [(binsum(X, b) - h) / sqb[b] for X in (A0, B0, B1)]
            half_same[b].add(a0[v], b0[v])
            half_ctrl[b].add(a0[v], b1[v])
    out = dict(
        n_pairs=int(len(starts)),
        mean_counts_per_pixel=float(pos.mean()),
        pixel_corr=pix_same.value() - pix_ctrl.value(),
        pixel_corr_raw=pix_same.value(),
        pixel_corr_control=pix_ctrl.value(),
        half_corr={},
        half_corr_raw={},
        half_corr_control={},
        counts_per_electron={},
    )
    for b in BINS:
        s, c = half_same[b].value(), half_ctrl[b].value()
        rho = s - c
        out["half_corr"][b], out["half_corr_raw"][b], out["half_corr_control"][b] = rho, s, c
        out["counts_per_electron"][b] = (1 + rho) / (1 - rho)
    return out


def verdict(r):
    """One-paragraph reading of the measurement: is there charge sharing, and which method to use."""
    rho = r["half_corr"][4]
    if rho < 0.05:
        return (
            "INDEPENDENT NOISE (half correlation %.2f at 4x4 binning). Binomial halves are valid N2N pairs: "
            "use Noise2Noise." % rho
        )
    return (
        "CHARGE SHARING (half correlation %.2f at 4x4 binning, ~%.1f counts per electron). The binomial halves "
        "share electrons, so N2N learns part of the noise and gains little (our simulation: half correlation 0.3 "
        "left N2N 6.0 deg vs 6.9 deg conventional, against 2.7 vs 6.2 deg without charge sharing). If you have the "
        "raw event data, merge each electron's cluster into one count before splitting; otherwise use the blind "
        "patch (denoise(..., method='blind_patch'), chosen automatically by method='auto')." % (rho, r["counts_per_electron"][4])
    )


def plot(r, fn, title):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(4.2, 3.2), dpi=150)
    b = list(BINS)
    ax.plot(
        b, [r["half_corr"][x] for x in b], "o-", color="#b5367a", label="binomial halves (charge sharing)"
    )
    ax.plot(b, [r["half_corr_control"][x] for x in b], "o--", color="#888", label="control: next frame")
    ax.axhline(0, color="k", lw=0.5)
    ax.set_xscale("log", base=2)
    ax.set_xticks(b)
    ax.set_xticklabels(b)
    ax.set_xlabel("binning (pixels)")
    ax.set_ylabel("correlation of halves")
    ax.set_title(title, fontsize=9)
    ax.legend(fontsize=7, frameon=False)
    fig.tight_layout()
    fig.savefig(fn)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument(
        "path", help="file with raw counts: .h5/.hdf5 (optionally file.h5::dataset), .npy or .npz"
    )
    ap.add_argument("--key", help="dataset name inside the file (default: the largest 3D/4D dataset)")
    ap.add_argument("--frames", type=int, default=1000, help="frame pairs to use (default 1000)")
    ap.add_argument("--out", default=None, help="output folder (default: next to the data)")
    a = ap.parse_args()
    data = open_frames(a.path, a.key)
    r = measure(data, a.frames)
    print(
        "\npixel-neighbour correlation  %.3f   (raw %.3f, control %.3f)"
        % (r["pixel_corr"], r["pixel_corr_raw"], r["pixel_corr_control"])
    )
    print("binning  half-corr  control  counts/electron")
    for b in BINS:
        print(
            "  %dx%d    %6.3f    %6.3f    %.2f"
            % (b, b, r["half_corr"][b], r["half_corr_control"][b], r["counts_per_electron"][b])
        )
    v = verdict(r)
    print("\n" + v)
    out = Path(a.out) if a.out else Path(str(a.path).split("::")[0]).parent
    out.mkdir(parents=True, exist_ok=True)
    stem = (
        "charge_sharing_"
        + Path(str(a.path).split("::")[0]).stem
        + ("_" + str(a.path).split("::")[1].replace("/", "_") if "::" in str(a.path) else "")
    )
    r["verdict"] = v
    r["data"] = str(a.path)
    json.dump(r, open(out / (stem + ".json"), "w"), indent=1)
    plot(r, out / (stem + ".png"), Path(str(a.path)).name)
    print("wrote", out / (stem + ".json"), "and .png")


if __name__ == "__main__":
    main()
