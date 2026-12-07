"""Fast synthetic tests (no real data).

    python tests/test_core.py      # or: pytest tests
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
import numpy as np
import torch

from denoise4dstem.detect import detect, ring_windows, threshold_interp
from denoise4dstem.filters import gaussian, masked_gaussian
from denoise4dstem.geometry import Cart, SeamGeometry
from denoise4dstem.n2n import even_project, predict, train
from denoise4dstem.noise import flatten
from denoise4dstem.orientation import band_coeffs, dphi, orient

RNG = np.random.default_rng(0)


def test_binomial_halves_of_poisson_uncorrelated():
    lam = RNG.uniform(1, 20, 200_000)
    k = RNG.poisson(lam)
    a = RNG.binomial(k, 0.5)
    b = k - a
    # the halves are independent Poisson(lam/2): the residuals about lam/2 are uncorrelated
    r = np.corrcoef(a - lam / 2, b - lam / 2)[0, 1]
    assert abs(r) < 0.01
    assert abs(np.mean(a) - np.mean(lam) / 2) < 0.05


def test_even_project_removes_odd_harmonics():
    th = np.arange(180) * 2 * np.pi / 180
    x = np.cos(2 * th) + 0.7 * np.sin(3 * th) + 0.3 * np.cos(th)
    y = even_project(torch.tensor(x[None], dtype=torch.float64)).numpy()[0]
    assert np.allclose(y, np.cos(2 * th), atol=1e-10)


def test_cart_of_radially_symmetric_polar_is_radially_symmetric():
    rmin, nr, nth = 20, 40, 180
    prof = np.exp(-0.5 * ((np.arange(nr) - 15) / 4.0) ** 2)
    C = Cart(rmin, nr, nth, rmax=55)
    img = C(np.repeat(prof[:, None], nth, 1))
    expected = np.interp(C.r - rmin, np.arange(nr), prof)  # depends on radius only
    assert np.allclose(img[~C.out], expected[~C.out], atol=1e-5)


def test_empty_ring_threshold_gives_one_percent_fp():
    n, S = 1500, 80
    C = Cart(5, 34, 180, rmax=S // 2)
    R = C.r
    X = RNG.normal(size=(n, S, S))  # pure noise frames (already Cartesian)
    XA, XB = RNG.normal(size=(200, S, S)), RNG.normal(size=(200, S, S))
    win = ring_windows(R, {"w": 18.0}, valid=~C.out)
    null = (R >= 25) & (R <= 36) & ~C.out
    d = detect(X, XA, XB, gaussian(1.0), None, R, C.out, win, null, nsub=200)
    t = d.threshold("w", 0.01)
    # noise everywhere: the fraction of frames with a window maximum above t should be ~1%
    fp = (d.heights["w"] > t).mean()
    assert 0.002 <= fp <= 0.025, fp
    assert np.isfinite(threshold_interp(d.lam, d.ts, d.area["w"], 0.05))


def test_masked_gaussian_preserves_constant_inside_mask():
    yy, xx = np.mgrid[:64, :64]
    mask = np.hypot(yy - 32, xx - 32) < 25
    out = masked_gaussian(mask, 2.0)(np.where(mask, 3.0, 0.0))
    assert np.allclose(out[mask], 3.0, atol=1e-5)
    assert np.all(out[~mask] == 0)


def test_c2_phase_recovers_arc_orientation():
    rmin, nr, nth = 30, 40, 180
    th = np.arange(nth) * 360.0 / nth
    for phi0 in (10.0, 47.0, 133.0):
        arcs = np.exp(-0.5 * (dphi(th, phi0) / 12.0) ** 2)
        P = (np.exp(-0.5 * ((np.arange(nr)[:, None] - 20) / 3.0) ** 2) * arcs[None])[None]
        assert dphi(orient(P, rmin, rmin + 20)[0], phi0) < 0.5
    assert band_coeffs(P, rmin, rmin + 20).shape == (1, nth // 2 + 1)


def test_flatten_unit_sd_and_zero_median():
    X = RNG.poisson(5.0, size=(3, 10, 36)).astype(np.float32)
    Y = flatten(X)
    assert np.allclose(Y.std(axis=(1, 2)), 1, atol=1e-5)
    assert np.allclose(np.median(Y, axis=2), 0, atol=1e-5)


def test_seam_inpaint_fills_with_ring_mean():
    g = SeamGeometry(20, seam_y=30, seam_x=None, seam_half_width=1)
    frame = np.ones((40, 40)) * 2.0
    frame[g.seam_mask((0, 0))] = 100.0
    assert np.allclose(g.inpaint(frame), 2.0)
    assert g.seam_mask((3, 0))[33].all() and not g.seam_mask((3, 0))[30].any()


def test_train_runs_one_epoch():
    X = RNG.normal(size=(8, 12, 36)).astype(np.float32)
    m = train(X, X + 0.1, epochs=1)
    assert predict(m, X).shape == X.shape
    mp = train(np.abs(X), np.abs(X), loss="poisson", epochs=1)
    assert (predict(mp, np.abs(X)) > 0).all()


def test_patch_size_from_half_correlation():
    from denoise4dstem.blindpatch import half_correlation, patch_size

    rng = np.random.default_rng(0)
    lam = np.full((400, 24, 60), 3.0)
    k = rng.poisson(lam)
    a = rng.binomial(k, 0.5)  # independent counts
    assert patch_size(half_correlation(a.astype(np.float32), (k - a).astype(np.float32), lag=3)) is None
    e = rng.poisson(lam / 3)
    k = e + np.roll(e, 1, 1) + np.roll(e, -1, 1)  # each electron counted in 3 radial bins
    a = rng.binomial(k, 0.5)
    C = half_correlation(a.astype(np.float32), (k - a).astype(np.float32), lag=3)
    assert patch_size(C) == (2, 0)


def test_blind_patch_target_does_not_see_its_patch():
    import torch
    from denoise4dstem.blindpatch import STRIDE, hide

    torch.manual_seed(0)
    x = torch.randn(4, 1, 24, 64)
    hr, ht = 3, 1
    xin, cen = hide(x, 2, 5, hr, ht)
    changed = (xin != x)[0, 0]
    ys, xs = torch.nonzero(cen[0, 0], as_tuple=True)
    for y, xx in zip(ys.tolist(), xs.tolist()):  # every target sits in a fully replaced patch
        for dy in range(-hr, hr + 1):
            for dx in range(-ht, ht + 1):
                if 0 <= y + dy < 24:
                    assert changed[y + dy, (xx + dx) % 64]
    assert len(ys) == len(range(2, 24, STRIDE)) * (64 // STRIDE)


if __name__ == "__main__":
    for name, f in list(globals().items()):
        if name.startswith("test_"):
            f()
            print("ok ", name)
