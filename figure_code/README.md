# Figure code

Scripts that check the released data and redraw the figures. They read only [`data/`](../data/README.md) and make no model calls. Run them from the repository root.

```bash
python -m pip install numpy matplotlib
python figure_code/audit_draft.py          # verify checksums and recompute the headline numbers
python figure_code/make_figures.py         # redraw the data figures
```

## Data figures

[`make_figures.py`](make_figures.py) writes each figure as a vector PDF and a 300 dpi PNG into [`figures/`](../figures/). Every figure is laid out in inches at its print width, 6.30 in for full-width figures and 3.03 in for column figures, so the type keeps its nominal size. The script uses STIX Two when it is installed (TeX Live ships it) and falls back to the STIX fonts bundled with matplotlib.

| Output | Shows |
|:--|:--|
| `synthetic_populations` | Hybrid load against genome size, predictors of hybrid loss, and interventions on an isolated population |
| `population_isolation` | Isolation index of the six hard-interface populations, with the twelve controls |
| `repair_overclaims` | Repairs the agent reports as working although an executable check rejects them |
| `model_exchange` | Success against cost per success, and success of all sixteen planner→executor pairings |

## Overview figure

The overview starts from an illustration in a hand-drawn style, [`overview/artwork_raw.png`](overview/artwork_raw.png). [`overview/clean_artwork.py`](overview/clean_artwork.py) erases its lettering, using the text boxes in [`overview/ocr.json`](overview/ocr.json), fits the title banner to its title, and writes [`overview/artwork.png`](overview/artwork.png). [`overview/typeset_overview.py`](overview/typeset_overview.py) then sets every label as selectable vector text: each label has an anchor and a free width in pixels of the artwork, and all labels of one role share the largest size at which every one of them fits. Cleaning needs Pillow and SciPy; typesetting needs XeLaTeX, the [Kalam](https://fonts.google.com/specimen/Kalam) font (SIL Open Font License), and STIX Two Math, and writes the SVG with PyMuPDF. Set `KALAM_DIR` or `STIX_DIR` if the fonts are not found.

```bash
python figure_code/overview/clean_artwork.py      # writes figure_code/overview/artwork.png
python figure_code/overview/typeset_overview.py   # writes figures/overview.pdf and figures/overview.svg
```

## More plots

| Script | Output |
|:--|:--|
| [`build_executor_matrix_figure.py`](build_executor_matrix_figure.py) | `figures/executor_dominance_full.png`: success of every planner→executor pairing |
| [`build_difficulty_figure.py`](build_difficulty_figure.py) | `figures/scaling_difficulty.png`: success by single-Opus cost per task; run with `--baseline data/baselines/n250_single-opus.json` |
| [`build_evo_convergence_figure.py`](build_evo_convergence_figure.py) | `figures/evo_convergence.png`: best success during design search |
| [`build_typed_crossover_figure.py`](build_typed_crossover_figure.py) | `figures/typed_crossover.png`: module exchange across typed interfaces |
