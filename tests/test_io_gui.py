"""Tests of the file readers and of the viewer (the viewer test needs a display; run it directly, not under CI).

    python tests/test_io_gui.py            # readers, then the viewer on a small synthetic scan with three methods
"""

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np

from denoise4dstem.io import as_counts, load_cube, save_cube


def synthetic(ny=12, nx=16, S=128, seed=0):
    """Counts of a small scan: direct beam, diffuse background, a pair of arcs whose direction varies over the scan."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:S, :S] - S / 2 + 0.5
    r = np.hypot(yy, xx)
    th = np.arctan2(yy, xx)
    out = np.zeros((ny, nx, S, S), np.uint16)
    for i in range(ny):
        for j in range(nx):
            t0 = 0.6 + 0.5 * np.sin(i / 3) + 0.03 * j
            lam = (
                400 * np.exp(-(r**2) / 18)
                + 3 * np.exp(-r / 40)
                + 4 * np.exp(-((r - 38) ** 2) / 8) * np.cos(th - t0) ** 8
            )
            out[i, j] = rng.poisson(lam)
    return out


def test_readers():
    f = synthetic(4, 4, 64)
    d = tempfile.mkdtemp()
    p = lambda n: os.path.join(d, n)
    save_cube(p("a.h5"), f)
    save_cube(p("a.npy"), f)
    save_cube(p("a.npz"), f)
    for n in ("a.h5", "a.npy", "a.npz", "a.h5::data"):
        assert np.array_equal(load_cube(p(n)), f), n
    np.save(p("stack.npy"), f.reshape(16, 64, 64))
    assert load_cube(p("stack.npy")).shape == (4, 4, 64, 64) and load_cube(p("stack.npy"), (2, 8)).shape == (
        2,
        8,
        64,
        64,
    )
    np.save(p("odd.npy"), f.reshape(16, 64, 64)[:15])
    try:
        load_cube(p("odd.npy"))
        raise AssertionError("no error for a stack without a scan shape")
    except ValueError as e:
        assert "scan_shape" in str(e)
    try:
        import tifffile

        tifffile.imwrite(p("a.tif"), f.reshape(16, 64, 64))
        assert np.array_equal(load_cube(p("a.tif")), f)
    except ImportError:
        pass
    with open(p("a.mib"), "wb") as fh:  # Merlin: a 384-byte header before every frame, big-endian
        for k, fr in enumerate(f.reshape(16, 64, 64)):
            fh.write(("MQ1,%06d,00384,01,0064,0064,U16,   1x1,01," % (k + 1)).encode().ljust(384))
            fh.write(fr.astype(">u2").tobytes())
    assert np.array_equal(load_cube(p("a.mib")), f)
    e = np.zeros((16, 130, 128), "<f4")
    e[:, :128] = np.arange(16)[:, None, None]
    e.tofile(p("a.raw"))  # EMPAD
    a = load_cube(p("a.raw"))
    assert a.shape == (4, 4, 128, 128) and a[3, 3, 0, 0] == 15
    assert as_counts(np.array([[-0.4, 1.6]])).tolist() == [[0, 2]] and as_counts(f) is f


def test_gui(methods=("gaussian", "n2n", "blind_patch")):
    import time
    import tkinter as tk
    from denoise4dstem.gui import App

    d = tempfile.mkdtemp()
    src = os.path.join(d, "scan.h5")
    save_cube(src, synthetic())
    root = tk.Tk()
    app = App(root, src)
    app.rmin.set(20)
    app.rmax.set(55)
    root.update()
    assert app.frames.shape == (12, 16, 128, 128)
    app.fig.savefig(os.path.join(d, "gui_before.png"))
    for m in methods:
        t = time.time()
        app.run(m, wait=True)
        assert (
            app.out is not None and app.out["method"] == m and app.out["cartesian"].shape == (192, 110, 110)
        ), app.status.cget("text")
        print("%-12s %.0f s   %s" % (m, time.time() - t, app.status.cget("text")[:60]), flush=True)
    app.random()
    app.log.set(True)
    app.cmap.set("viridis")
    app.vmax.set(60)
    app.draw()
    root.update()
    app.log.set(False)
    app.cmap.set("magma")
    app.vmax.set(100)
    app.idx.set(37)
    app.draw()
    root.update()
    app.fig.savefig(os.path.join(d, "gui_after.png"))
    out = os.path.join(d, "denoised.h5")
    app.write(out)
    assert load_cube(out).shape == (12, 16, 110, 110)
    root.destroy()
    print("screenshots and saved cube in", d)


if __name__ == "__main__":
    test_readers()
    print("readers ok")
    test_gui()
