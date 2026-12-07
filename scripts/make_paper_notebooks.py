"""Write notebooks/paper_main.ipynb and notebooks/paper_supporting.ipynb: every figure and table of the paper, in
order, each redrawn by its own script from the saved results under outputs/, with its caption and the numbers quoted
in the text. The captions are taken from the manuscript sources in paper/ (kept local), so run this after the text
changes.                                   usage: python scripts/make_paper_notebooks.py
"""
import io
import json
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
B = chr(92)
sys.path.insert(0, str(ROOT / "paper"))

# figure file, script (module name in scripts/), function, what it reads under outputs/
MAIN = [
    ("fig1_overview", "fig1_overview", "main", "preprocessed scan 1, `real_full/scan01_Blind_patch.npz`, `real_maps.npz`"),
    ("fig2_diffraction", "fig2_diffraction", "main", "`real_full/scan01_Flattened.npz`, `real_full/scan01_Blind_patch.npz`, `py4dstem/` (scans 1, 3, 6)"),
    ("fig3_peakmaps", "fig3_peakmaps", "main", "`py4dstem/series/` (peaks of every scan), `py4dstem_series.json`"),
    ("fig4_direction", "fig_paper", "main", "`real_maps.npz`, `direction_interface.npz`, `ratio_scan1.npz`, `real_full/scan01_*.npz`"),
    ("fig5_volume", "fig5_volume", "main", "`sim/abtem_two_layers.npz` (multislice, `sim/abtem_two_layers.py`), `real_maps.npz`, `direction_interface.npz`, `layer_share.json` (written by `figS_layer_share.py`)"),
]
SI = [
    ("figS_scan_to_scan", "figS_scan_to_scan", "main", "`real_full/scan0[12]_N2N_scan-to-scan_big.npz`, `real_full/scan0[12]_Blind_patch.npz`; writes `scan_to_scan.json`"),
    ("figS_sim_detectors", "figS_sim_detectors", "main", "`sim/sim_benchmark.json`, `sim/charge_sharing_benchmark.json`, `sim/blind_patch_sim.json`; writes `sim_detectors.json`"),
    ("figS_pattern_correlation", "107_pattern_correlation", "main", "`real_full/scan01_*.npz`, `real_full/scan02_Flattened.npz`; writes `pattern_correlation.json`"),
    ("figS_frames_to_match_peaks", "106_frames_to_match_peaks", "figure", "`py4dstem/match/` (peaks of averaged patterns); writes `frames_to_match_peaks.json`"),
    ("figS_dose", "fig4_damage", "main", "`real_maps.npz`, `real_full/scan0?_Flattened.npz`"),
    ("figS_direction_repeat", "figS_direction_repeat", "main", "`real_maps.npz`"),
    ("figS_110", "fig4_options", "main", "`ratio_scan1.npz`, `real_full/scan01_*.npz`"),
    ("figS_110_repeat", "fig45_110_fine", "main", "`ratio_scan1.npz`, `real_maps.npz`, `real_full/scan0[12]_*.npz`"),
    ("figS_disorder", "fig5_disorder_test", "main", "`sim/abtem_disorder.npz` (multislice), `real_full/scan01_*.npz`"),
    ("figS_raw_flattened", "95_raw_and_flattened", "main", "preprocessed scan 1, `real_full/scan01_Flattened.npz`"),
    ("figS_py4dstem", "91_fig_py4dstem", "main", "`py4dstem/` (patterns and peaks of scan 1)"),
    ("figS_py4dstem_series", "93_fig_py4dstem_series", "main", "`py4dstem/series/`, `py4dstem_series.json`"),
    ("figS_rose", "77_rose", "main", "`real_full/scan0?_*.npz`; writes `rose.json`"),
    ("fig_blind", "fig_blind", "main", "`tools_check/half_cov_reach.json`, `sim/reviewer.json`, preprocessed scan 1"),
]
# added after the co-authors' remarks; they follow the others in the Supporting Information
SI_ADDED = [
    ("figS_layer_share", "figS_layer_share", "main", "`real_full/scan0[12]_*.npz`, `real_maps.npz`, `direction_interface.npz`; writes `layer_share.json`"),
    ("figS_section_geometry", "figS_section_geometry", "main", "`layer_share.json`, `direction_interface.npz`"),
    ("figS_cut_options", "figS_cut_options", "main", "`layer_share.json`, `direction_interface.npz`"),
]
# the current manuscript files in paper/
MAIN_TEX, SI_TEX = "paper_draft_TW.tex", "si_sm_TW.tex"

SETUP = '''# Run once.  Needs the computed results under outputs/ (or the results bundle; see the README), not the raw data.
import sys, importlib, json
from pathlib import Path
REPO = Path.cwd().resolve().parent
sys.path[:0] = [str(REPO / "src"), str(REPO / "scripts")]
import matplotlib.pyplot as plt
from IPython.display import Image, display
from denoise4dstem.config import load_paths
paths = load_paths()
_done = set()

def show(png, script=None, func="main", args=()):
    """Draw a figure of the paper with its own script (once) and display the saved image."""
    script = script or png
    key = (script, func) + tuple(args)
    if key not in _done:
        argv, sys.argv = sys.argv, [script, *args]          # the scripts read their own command line, not the kernel's
        try:
            getattr(importlib.import_module(script), func)()
        finally:
            sys.argv = argv
        plt.close("all"); _done.add(key)
    display(Image(filename=str(paths.out("figures", png + ".png")), width=900))

def result(name):
    return json.load(open(paths.out(name + ".json")))'''

NUMBERS = '''# The numbers quoted in the text, read from the result files that the scripts wrote.
s, d, c, r = result("py4dstem_series"), result("direction_among_correct"), result("pattern_correlation"), result("rose")
print("Correct pair of peaks, scans 1..6 [%]")
for k in ("standard", "blind patch"):
    print("  %-12s" % k, " ".join("%3.0f" % v for v in s[k]["correct"]))
print("Direction, scan 1 against scan 2, median [deg]")
for k in ("standard", "blind patch"):
    print("  %-12s detected in scan 1: %.1f   correct in both scans: %.1f" % (k, d[k]["correct_scan1_deg"], d[k]["correct_both_deg"]))
print("Correlation with the second scan: one blind-patch pattern %.2f, 25 standard patterns %.2f, one standard pattern %.2f"
      % (c["blind patch"]["25"], c["standard 25"]["25"], c["standard 1"]["25"]))
print("Rose criterion, (200) arcs, scan 1: standard %.0f %%, blind patch %.0f %%" % (r["standard|200"]["percent_rose"][0], r["blind patch|200"]["percent_rose"][0]))
b = d["band"]
print("Overlap band: %d patterns, %.1f positions (%.0f nm) wide on average, in %d of 48 columns"
      % (b["n"], b["positions_per_column_mean"], b["width_nm_mean"], b["columns_with_band"]))'''

TABLE = '''# Table S1: correlation of the counts between neighbouring pixels, and between the two random halves of a pattern
# after b x b binning (control subtracted).  Written by tools/charge_sharing.py (scan 1) and scripts/43_cs_fit.py.
real = json.load(open(paths.out("tools_check", "charge_sharing_scan01_clean_frames.json")))
sim = json.load(open(paths.out("tools_check", "cs_model_stats.json")))
print("%-32s %9s %7s %7s %7s %7s" % ("", "neighbors", "1x1", "2x2", "4x4", "8x8"))
for name, m in (("Scan 1", real), ("Simulation, charge sharing", sim["cs"]), ("Simulation, independent counts", sim["iid"])):
    print("%-32s %9.2f " % (name, m["pixel_corr"]) + " ".join("%7.2f" % m["half_corr"][b] for b in ("1", "2", "4", "8")))'''


def markdown(tex):
    """a caption of the manuscript as Markdown."""
    from make_docx import runs

    out = ""
    tex = tex.replace(B + "arccos", "arccos").replace("$" + B + "mu$", "µ")  # not known to the converter
    for text, f in runs(tex.strip(), {}):
        lead, core, tail = text[: len(text) - len(text.lstrip())], text.strip(), text[len(text.rstrip()) :]
        if f.get("sup"):
            core = "<sup>%s</sup>" % core
        if f.get("bold") and core:
            core = "**%s**" % core
        if f.get("italic") and core:
            core = "*%s*" % core
        out += lead + core + tail
    return " ".join(out.split())


def cell(kind, src):
    cell.n = getattr(cell, "n", 0) + 1
    c = {"cell_type": kind, "id": "c%03d" % cell.n, "metadata": {}, "source": src.split("\n") and [l + "\n" for l in src.split("\n")][:-1] + [src.split("\n")[-1]]}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


def notebook(cells):
    meta = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python"}}
    return {"cells": cells, "metadata": meta, "nbformat": 4, "nbformat_minor": 5}


def figure_cells(label, item, caption):
    png, script, func, reads = item
    call = 'show("%s"' % png + (', "%s"' % script if script != png else "") + (', "%s"' % func if func != "main" else "") + ")"
    return [
        cell("markdown", "## %s" % label),
        cell("code", call),
        cell("markdown", "%s\n\n*Drawn by* `scripts/%s.py`; *reads* %s." % (caption, script, reads)),
    ]


if __name__ == "__main__":
    import assemble_paper as ap

    paper = ROOT / "paper"
    import os

    os.chdir(paper)
    from make_docx import arg

    main_tex = io.open(MAIN_TEX, encoding="utf-8").read()
    caps = [markdown(arg(main_tex, m.end() - 1)[0]) for m in re.finditer(r"\\caption\{", main_tex)]
    assert len(caps) == len(MAIN), len(caps)
    m = re.search(r"\\title\{\\textbf\{(.*?)\}\}", main_tex)
    title = m.group(1) if m else ap.TITLE
    cells = [
        cell(
            "markdown",
            "# Main-text figures\n\n%s\n\nEvery figure of the main text, in order, with its caption. Each figure is drawn by its own "
            "script in `scripts/` from results saved under `outputs/`; below each caption are the script and the files it reads. "
            "Nothing is trained here, and the notebook runs in a few minutes.\n\n"
            "For the method itself, see `03_denoise.ipynb` and `04_direction_map.ipynb`; for the Supporting Information, "
            "`paper_supporting.ipynb`." % title,
        ),
        cell("code", SETUP),
        cell("markdown", "## Numbers quoted in the text"),
        cell("code", NUMBERS),
    ]
    for n, (item, cap) in enumerate(zip(MAIN, caps), 1):
        cells += figure_cells("Figure %d" % n, item, cap)
    json.dump(notebook(cells), io.open(ROOT / "notebooks" / "paper_main.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)

    si = io.open(SI_TEX, encoding="utf-8").read()
    scaps = []
    for m in re.finditer(r"\\caption\{", si):
        scaps.append(arg(si, m.end() - 1)[0])
    assert len(scaps) == len(SI) + len(SI_ADDED) + 1, len(scaps)  # the figures and Table S1
    t0, t1 = si.index(B + "begin{table}"), si.index(B + "end{table}")
    pos = [m.start() for m in re.finditer(B + B + "caption" + B + "{", si)]
    table_cap = [c for c, q in zip(scaps, pos) if t0 < q < t1][0]
    fig_caps = [c for c, q in zip(scaps, pos) if not t0 < q < t1]
    order = ap.si_order()  # numbered as first cited in the main text
    SI_ = sorted(SI, key=lambda item: order.index(item[0])) + SI_ADDED
    cells = [
        cell(
            "markdown",
            "# Supporting Information\n\n%s\n\nFigures S1 to S%d and Table S1, in order, with their captions. Each figure is drawn by its "
            "own script in `scripts/` from results saved under `outputs/`." % (title, len(SI_)),
        ),
        cell("code", SETUP),
    ]
    for n, (item, cap) in enumerate(zip(SI_, fig_caps), 1):
        cells += figure_cells("Figure S%d" % n, item, markdown(cap))
    cells += [cell("markdown", "## Table S1\n\n" + markdown(table_cap)), cell("code", TABLE)]
    json.dump(notebook(cells), io.open(ROOT / "notebooks" / "paper_supporting.ipynb", "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print("wrote notebooks/paper_main.ipynb (%d figures) and notebooks/paper_supporting.ipynb (%d figures, 1 table)" % (len(MAIN), len(SI_)))
