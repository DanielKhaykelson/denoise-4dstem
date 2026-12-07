"""Read a 4D-STEM scan from the common file formats into one array (ny, nx, H, W), and write a denoised cube.

    from denoise4dstem.io import load_cube, save_cube
    frames = load_cube("scan.h5")                          # largest 3D / 4D dataset of the file
    frames = load_cube("scan.h5::entry/data", scan_shape=(60, 48))
    save_cube("denoised.h5", cube)

Formats (by extension):
    .h5 .hdf5 .emd .nxs   HDF5; the dataset is named after '::' or is the largest 3D / 4D dataset in the file
    .npy                  numpy array (memory-mapped)
    .npz .prz             numpy archive; member 'data' or the largest member
    .tif .tiff            image stack (needs the tifffile package)
    .mib                  Merlin / Medipix binary (one header per frame, unsigned integers)
    .raw                  EMPAD (float32, 130 x 128 per frame of which 128 x 128 are data)
    .dm3 .dm4             Gatan DigitalMicrograph (needs the ncempy package)

A file that holds frames as a stack (N, H, W) needs the scan shape (ny, nx); if it is not given and N is a square number
a square scan is assumed, otherwise a ValueError says so.  Tested here on .h5, .npy, .npz, .tif and on synthetic .mib
and .raw files; the .dm3 / .dm4 route goes through ncempy and was not tested on real files.
"""

from __future__ import annotations

import os
from typing import Optional, Tuple

import numpy as np

FORMATS = (
    ".h5",
    ".hdf5",
    ".emd",
    ".nxs",
    ".npy",
    ".npz",
    ".prz",
    ".tif",
    ".tiff",
    ".mib",
    ".raw",
    ".dm3",
    ".dm4",
)


def _to4d(a, scan_shape: Optional[Tuple[int, int]], name: str):
    """(N, H, W) -> (ny, nx, H, W); 4D arrays pass through."""
    if a.ndim == 4:
        return a
    if a.ndim != 3:
        raise ValueError(
            "%s: expected frames as (N, H, W) or (ny, nx, H, W), found shape %s" % (name, (a.shape,))
        )
    n = a.shape[0]
    if scan_shape is None:
        s = int(round(n**0.5))
        if s * s != n:
            raise ValueError("%s holds %d frames as a stack: give scan_shape=(ny, nx)" % (name, n))
        scan_shape = (s, s)
    ny, nx = scan_shape
    if ny * nx > n:
        raise ValueError(
            "%s: scan_shape %s needs %d frames, the file has %d" % (name, (scan_shape,), ny * nx, n)
        )
    return a[: ny * nx].reshape(ny, nx, *a.shape[1:])


def _h5(path: str, key: Optional[str]):
    import h5py

    with h5py.File(path, "r") as f:
        if key is None:
            found = []
            f.visititems(
                lambda n, o: (
                    found.append((o.size, n)) if isinstance(o, h5py.Dataset) and o.ndim in (3, 4) else None
                )
            )
            if not found:
                raise ValueError("%s: no 3D or 4D dataset" % os.path.basename(path))
            key = max(found)[1]
        return f[key][()]


def _mib(path: str):
    """Merlin binary: every frame is preceded by an ASCII header 'MQ1,seq,offset,nchips,W,H,dtype,...'."""
    with open(path, "rb") as f:
        head = f.read(384).decode("ascii", "replace").split(",")
    if head[0] != "MQ1":
        raise ValueError("%s: not a Merlin .mib file" % os.path.basename(path))
    off, w, h, typ = int(head[2]), int(head[4]), int(head[5]), head[6].strip()
    if typ[0] != "U":
        raise ValueError(
            "%s: pixel type %s is not supported (only unsigned-integer, non-raw .mib files)"
            % (os.path.basename(path), typ)
        )
    dt = np.dtype([("head", "S%d" % off), ("data", ">u%d" % (int(typ[1:]) // 8), (h, w))])
    return np.memmap(path, dtype=dt, mode="r")["data"]


def _mib_scan_shape(path: str) -> Optional[Tuple[int, int]]:
    """Scan shape from the .hdr file that Merlin writes next to the .mib, if it records one."""
    hdr = os.path.splitext(path)[0] + ".hdr"
    if not os.path.exists(hdr):
        return None
    kv = dict(l.split(":", 1) for l in open(hdr, errors="replace") if ":" in l)
    kv = {k.strip(): v.strip() for k, v in kv.items()}
    try:
        total, per = int(kv["Frames in Acquisition (Number)"]), int(kv["Frames per Trigger (Number)"])
        return (total // per, per) if per > 1 else None
    except (KeyError, ValueError):
        return None


def _empad(path: str):
    a = np.memmap(path, dtype="<f4", mode="r")
    n = a.size // (130 * 128)
    return a[: n * 130 * 128].reshape(n, 130, 128)[:, :128]


def load_cube(
    path: str, scan_shape: Optional[Tuple[int, int]] = None, key: Optional[str] = None
) -> np.ndarray:
    """-> frames (ny, nx, H, W).  path may be 'file.h5::dataset' (or 'file.npz::member'); scan_shape = (ny, nx) for files
    that hold a stack of frames.  Integer files stay integer; .npy, .mib and .raw are memory-mapped."""
    if "::" in path:
        path, key = path.split("::", 1)
    ext = os.path.splitext(path)[1].lower()
    name = os.path.basename(path)
    if ext in (".h5", ".hdf5", ".emd", ".nxs"):
        a = _h5(path, key)
    elif ext == ".npy":
        a = np.load(path, mmap_mode="r")
    elif ext in (".npz", ".prz"):
        z = np.load(path, allow_pickle=False)
        a = z[key or ("data" if "data" in z.files else max(z.files, key=lambda k: z[k].size))]
    elif ext in (".tif", ".tiff"):
        import tifffile

        a = tifffile.imread(path)
    elif ext == ".mib":
        a = _mib(path)
        scan_shape = scan_shape or _mib_scan_shape(path)
    elif ext == ".raw":
        a = _empad(path)
    elif ext in (".dm3", ".dm4"):
        from ncempy.io import dm

        with dm.fileDM(path) as f:
            a = np.asarray(f.getDataset(0)["data"])
    else:
        raise ValueError("%s: unknown format; supported: %s" % (name, " ".join(FORMATS)))
    return _to4d(a, scan_shape, name)


def as_counts(frames: np.ndarray) -> np.ndarray:
    """Integer counts for the binomial split: integer data pass through, float data are rounded (negative -> 0)."""
    if np.issubdtype(frames.dtype, np.integer):
        return frames
    return np.rint(np.clip(frames, 0, None)).astype(np.int32)


def save_cube(path: str, cube: np.ndarray, **attrs) -> None:
    """Write a cube as .npy, .npz (member 'data') or .h5 (dataset 'data', compressed; attrs as HDF5 attributes)."""
    ext = os.path.splitext(path)[1].lower()
    if ext == ".npy":
        np.save(path, cube)
    elif ext == ".npz":
        np.savez_compressed(path, data=cube)
    elif ext in (".h5", ".hdf5"):
        import h5py

        with h5py.File(path, "w") as f:
            d = f.create_dataset("data", data=cube, compression="gzip", compression_opts=4)
            for k, v in attrs.items():
                d.attrs[k] = v
    else:
        raise ValueError("save as .npy, .npz or .h5")
