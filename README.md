# denoise-4dstem

Self-supervised denoising of **low-dose 4D-STEM** diffraction patterns, for beam-sensitive materials and for
detectors that share charge between pixels.

Each pattern is denoised from **its own counts**: no second exposure, no clean reference, no neighboring probe
positions. Two networks cover the two kinds of detector, and one measurement on your data tells which one to use.

| Your detector | Method | Idea |
|---|---|---|
| counts every electron in one pixel (true counting camera, clustered event data) | **Noise2Noise with a binomial split** (`n2n`) | split the counts of a frame at random into two halves and train one half to predict the other |
| spreads an electron over several pixels (**charge sharing**, e.g. Medipix / Timepix in frame mode) | **structured blind-spot network** (`blind_patch`) | predict every pixel from the rest of the frame, with a patch hidden that is as large as the reach of the shared charge |

`method="auto"` measures the correlation between the two halves of a binomial split and picks for you.

![Viewer: one frame before and after](https://raw.githubusercontent.com/DanielKhaykelson/denoise-4dstem/main/docs/gui_example.png)

## Install

```bash
git clone https://github.com/DanielKhaykelson/denoise-4dstem
cd denoise-4dstem
conda env create -f environment.yml
conda activate denoise4dstem
```

This one environment runs everything in the repository: the package and the viewer, the notebooks (JupyterLab is
included), the scripts behind the paper with their py4DSTEM peak finding, the multislice simulations (abTEM) and the
tests. It uses Python 3.11 and the versions the paper was run with (PyTorch 2.6, py4DSTEM 0.14.18, abTEM 1.0.9). A
CUDA GPU is used if there is one; without it the same environment runs on the CPU.

To use only the denoiser in an environment of your own, install the package from PyPI:

```bash
pip install denoise-4dstem
```

This needs Python 3.9 or newer and brings numpy, scipy, torch, h5py and matplotlib. `pip install denoise-4dstem[formats]`
adds the readers for `.tif` stacks and Gatan `.dm3` / `.dm4`. The toy dataset, the notebooks and the paper scripts are
not part of the PyPI package; they come with the repository.

## Three ways to use it

### 1. The viewer

```bash
denoise4dstem-gui scan.h5          # or: python -m denoise4dstem.gui
```

Open a file, set the radial range that holds your reflections (two circles on the image), click a method. The right
window then shows the same frame denoised. Move the slider or click *Random* to compare other frames, change the
contrast, the color map or the log scale, and save the denoised cube when you are satisfied.

### 2. One function

```python
from denoise4dstem.io import load_cube, save_cube
from denoise4dstem.api import denoise

frames = load_cube("scan.h5")                        # (ny, nx, H, W) integer counts
out = denoise(frames, method="auto", rmin=36, rmax=103)

out["cartesian"]          # (ny*nx, 2*rmax, 2*rmax) denoised patterns
out["method"]             # what "auto" chose
out["half_correlation"]   # the measurement it chose by
save_cube("denoised.h5", out["cartesian"])
```

`rmin`, `rmax`: the radial range, in pixels from the direct beam, that holds your reflections plus an empty ring
beyond them. Other methods, for comparison: `gaussian` (the standard analysis), `n2n_big`, `n2n_neighbours`,
`n2n_scan` (needs a second scan), `n2v`, `n2s`, `n2score`, `pca`, `nmf`, `nlm`, `tv`.

### 3. Notebooks

| Notebook | Question it answers |
|---|---|
| [`01_charge_sharing.ipynb`](notebooks/01_charge_sharing.ipynb) | Does my detector share charge? Which method should I use? |
| [`02_dose_decay.ipynb`](notebooks/02_dose_decay.ipynb) | How fast do my reflections fade (critical dose)? |
| [`03_denoise.ipynb`](notebooks/03_denoise.ipynb) | Denoise one scan and compare it with the standard analysis |
| [`04_direction_map.ipynb`](notebooks/04_direction_map.ipynb) | Turn the denoised patterns into a map of the fiber direction, one pattern per position |
| [`paper_main.ipynb`](notebooks/paper_main.ipynb) | Every main-text figure of the paper, each drawn by its script in `scripts/` |
| [`paper_supporting.ipynb`](notebooks/paper_supporting.ipynb) | Every Supporting Information figure and Table S1 |

Notebooks 01, 03 and 04 run out of the box on the toy dataset `data/toy_cellulose_sim.h5` (28 MB): a simulated cellulose
scan, 32 x 32 positions, on a charge-sharing detector, with the true orientations in `truth/` (made by
`scripts/make_toy_data.py`). For your own data, change `PATH` in the first cell. The two paper notebooks read the results in `outputs/`
(made by the scripts, or from the results bundle once it is released); under each figure they list the files it reads.

Each one needs only a path and two or three numbers.

## File formats

`load_cube` reads `.h5` / `.hdf5` / `.emd` (`file.h5::dataset` to name the dataset), `.npy`, `.npz`, `.tif`,
Merlin `.mib`, EMPAD `.raw` and Gatan `.dm3` / `.dm4`. Files that hold the frames as one stack need
`scan_shape=(ny, nx)`. The `.dm3` / `.dm4` route has not been tested on real files yet.

## What to expect

On a multislice simulation of cellulose at the dose of our real scans (about 62,000 electrons per pattern), median
error of the (200) orientation:

| Detector | Standard (flatten + Gaussian) | Noise2Noise, binomial split | Blind patch |
|---|---|---|---|
| independent counts | 6.2° | 3.6° | **2.9°** |
| charge sharing (fitted to our Medipix3) | 6.8° | 5.8° | **2.5°** |

Limits worth knowing:

- The blind patch reconstructs each pixel from its surroundings. Arcs, rings and strong spots are kept; a **weak,
  sharp feature smaller than the hidden patch can be lost**. Use `n2n` where such features matter.
- The blind patch needs 64 network passes per frame: about 15 minutes for a few thousand frames on one GPU, against
  about one minute for `n2n`.
- Below roughly a quarter of that dose, the reflections were not recovered by any of the methods we tried.
- Always look at the standard result next to the denoised one.

## Repository layout

| Path | Content |
|---|---|
| `src/denoise4dstem/` | the package: `api` (one call), `io` (readers), `gui` (viewer), `blindpatch`, `n2n`, `methods`, `mapping`, and the analysis modules used by the paper's scripts |
| `tools/` | two stand-alone command-line checks: `charge_sharing.py`, `dose_decay.py` |
| `notebooks/` | the notebooks above |
| `scripts/` | the scripts that produce the paper's numbers and figures, listed in [`scripts/README.md`](scripts/README.md) |
| `sim/` | the abTEM (multislice) scripts: the simulated diffraction library and the two simulations of the paper |
| `tests/` | fast tests on synthetic data: `python tests/test_core.py`, `python tests/test_io_gui.py` (or `pytest`) |

To re-run the paper's analysis, copy `config/paths.example.json` to `config/paths.json`, point it at the data, and
follow the order in `scripts/README.md`. On Windows with conda, set `KMP_DUPLICATE_LIB_OK=TRUE` if OpenMP complains.

## Citation

If you use this code, please cite the preprint:

D. Khaykelson, M. Nero, T. Willhammar, "Mapping Cellulose in the Plant Cell Wall by Self-Supervised Denoising of
Low-Dose 4D-STEM Data", [arXiv:2612.07499](https://arxiv.org/abs/2612.07499) (2026).

Related: [`dino-4dstem`](https://github.com/DanielKhaykelson/dino-4dstem), label-free classification of 4D-STEM
diffraction patterns, which also includes Noise2Noise with a binomial split.

## License

MIT.
