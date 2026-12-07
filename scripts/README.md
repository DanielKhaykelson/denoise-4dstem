# Scripts behind the paper

Run from the repository root, after copying `config/paths.example.json` to `config/paths.json` and pointing it at
the data. Everything is written under `outputs/`. The numbered scripts compute, in this order; the `fig*.py` scripts
draw from what the numbered scripts wrote. Setting the environment variable `FIG_SUFFIX` writes a figure under a suffixed name
beside the current one. The notebooks `paper_main.ipynb` and `paper_supporting.ipynb` call the
figure scripts in the order of the paper and list, under each figure, the files it reads.

All of them, including the py4DSTEM steps (`90`, and `92 ... detect`) and the multislice simulations
(`sim/abtem_*.py`, abTEM), run in the environment of `environment.yml`.

## Computation

| Script | What it does |
|---|---|
| `00_ingest_dose_series.py` | Raw dose series (six scans) to clean, centered frames |
| `32_real_benchmark.py` | Standard (flattened) patterns, Noise2Noise with a binomial split and Noise2Noise with two exposures for every scan, saved under `outputs/real_full/` |
| `59_blind_patch_real.py` | Blind-patch patterns of every scan (network defined in `56_cs_candidates.py`, `55_corrected_loss_test.py`) |
| `34_real_maps.py` | Direction and arc-strength maps of every scan, from the saved patterns (ring fit) |
| `84_direction_and_interface.py` | Direction in scan 1 against scan 2, and the band where the two wall layers overlap |
| `97_ratio_scan1.py` | The (110) ring in scan 1: direction and (110)/(200) ratio |
| `89_py4dstem_export.py`, `90_py4dstem_peaks.py` | Scan 1 as cubes for py4DSTEM, and its peak finding |
| `92_py4dstem_series.py` | py4DSTEM peak finding over the six scans, standard, Noise2Noise with a binomial split, Noise2Noise with two exposures, blind patch |
| `77_rose.py` | Rose criterion for the arcs in every scan (Figure S7) |
| `104_frames_to_match.py`, `106_frames_to_match_peaks.py` | How many averaged standard patterns equal one blind-patch pattern (Figure S10) |
| `107_pattern_correlation.py` | Correlation of single patterns with the second scan (Figure S6) |
| `112_direction_among_correct.py` | Direction difference among correct detections, and the width of the overlap band (numbers in the text) |
| `113_scan_rotation.py` | Rotation between scan and detector axes, estimated from the descan |
| `29_sim_background.py` | Measured background of scan 1 used by the simulation (`sim/background_scan01.npz`); `--check` compares without writing |
| `30_sim_calibrate.py` | Signal scale of the simulated detector frames (`sim/kappa.json`) |
| `43_cs_fit.py` | Charge-sharing detector model fitted to scan 1 (Table S1) |
| `31_sim_benchmark.py`, `41_charge_sharing.py`, `58_blind_patch_sim.py`, `44_rescore_sim.py` | The methods on simulated scans with independent counts and with charge sharing (Figure S3) |
| `61_reviewer.py`, `60_blind_patch_variants.py` | Blind-patch checks on the simulation: patch size, seeds, strength of charge sharing (Figure S2) |

## Figures

The Supporting Information is numbered in the order in which the main text cites it.

| Script | Figure |
|---|---|
| `fig1_overview.py` | Figure 1 |
| `fig2_diffraction.py` | Figure 2 |
| `fig3_peakmaps.py` | Figure 3 |
| `fig_paper.py` | Figure 4 (and shared drawing code) |
| `fig5_volume.py` | Figure 5 |
| `figS_scan_to_scan.py` | Figure S1 |
| `fig_blind.py` | Figure S2 |
| `figS_sim_detectors.py` | Figure S3 |
| `93_fig_py4dstem_series.py` | Figure S4 |
| `95_raw_and_flattened.py` | Figure S5 |
| `107_pattern_correlation.py` | Figure S6 |
| `77_rose.py` | Figure S7 |
| `fig4_damage.py` | Figure S8 |
| `91_fig_py4dstem.py` | Figure S9 |
| `106_frames_to_match_peaks.py figure` | Figure S10 |
| `figS_direction_repeat.py` | Figure S11 |
| `fig4_options.py`, `fig45_110_fine.py` | Figures S12, S13 |
| `fig5_disorder_test.py` | Figure S14 |
| `figS_layer_share.py` | Figure S15 (writes `outputs/layer_share.json`, which `fig5_volume.py` reads: run it before Figure 5) |
| `figS_section_geometry.py` | Figure S16 |
| `figS_cut_options.py` | Figure S17 |
| `fig_charge_sharing.py` | writes the simulated-detector statistics of Table S1 |
| `fig_toc.py` | Table-of-contents graphic |

## Helpers

| Script | What it does |
|---|---|
| `make_toy_data.py` | Writes the toy dataset `data/toy_cellulose_sim.h5` |
| `make_user_notebook_04.py` | Writes `notebooks/04_direction_map.ipynb` |
| `make_paper_notebooks.py` | Writes the two paper notebooks (reads the captions from the manuscript sources) |
| `peaks2d.py`, `fig_overview.py` | Shared code imported by the scripts above |
