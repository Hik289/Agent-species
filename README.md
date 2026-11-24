<div align="center">
  <h1>Agent Species</h1>
  <p>
    <a href="data/"><img alt="Released data" src="https://img.shields.io/badge/Data-Released-b31b1b.svg"></a>
    <a href="LICENSE"><img alt="MIT license" src="https://img.shields.io/badge/License-MIT-green.svg"></a>
    <a href="#reproduce"><img alt="Python 3.9+" src="https://img.shields.io/badge/Python-3.9%2B-3776AB.svg"></a>
    <a href="#reproduce"><img alt="Check the saved results" src="https://img.shields.io/badge/Reproduce-Offline-3776AB.svg"></a>
  </p>
  <p><strong>Agent Evolution and Model Roles</strong><br>
  Testing how agent parts work together</p>
</div>

<p align="center">
  <img src="figures/combined_overview_vector_text.png" width="96%" alt="Population evolution, module exchange under soft and strict interface rules, offspring evaluation, and compatibility analysis. Colors show which parent contributed each part.">
</p>
<p align="center">
  <a href="figures/combined_overview_vector_text.pdf">PDF with vector labels</a> ·
  <a href="figures/combined_overview_vector_text.svg">Editable SVG</a>
</p>

## Overview

Agent Species studies how agent parts work together. We examine module exchange in evolving populations and model assignments in a fixed workflow for planning and execution.

## Agent populations

We evolve agents built from connected modules, exchange parts between parents, and evaluate the new agents on tasks. Soft messages may remain usable after exchange; a strict type check can reject a mismatched connection. Offspring scores form a compatibility matrix, which we use to identify and assess candidate groups.

[Close-up of typed module exchange](figures/typed_crossover.png)

## Model roles

The planner writes a plan at the start of a task. The executor follows the plan, takes actions, and uses feedback to decide what to do next.

The planner runs once, while the executor makes repeated calls. We test how the model assigned to each role affects task success and the cost of model calls. The comparisons include pairs from different model families, pairs that use the same model, and agents that use a single model throughout. All follow the same task rules and budgets. The tasks come from ALFWorld, a text environment for household activities. [ALFWorld](https://alfworld.github.io/)

## Reproduce

You can check the saved results and redraw the figures without making API calls. First, download the repository and check the data.

~~~bash
git clone https://github.com/Hik289/Agent-species.git
cd Agent-species
python3 figure_code/audit_draft.py
~~~

The check verifies file checksums and task counts, then prints task success and cost per success. Cost per success is total API spending divided by the number of tasks solved. The total includes spending on failed attempts.

To redraw the figures, create a Python environment and install the plotting packages.

~~~bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install matplotlib numpy
python figure_code/build_typed_crossover_figure.py
python figure_code/build_executor_matrix_figure.py
python figure_code/build_evo_convergence_figure.py
~~~

These commands draw the diagram of agent parts, the planner–executor comparison, and the search curves. The main overview is supplied as a PNG preview, a PDF with selectable vector labels, and an SVG with editable text. The illustration beneath the labels remains a raster image. [Overview sources and label editing](figure_code/README.md)

The difficulty plot compares tasks by how much single Opus spent on them. To redraw it, pass the original results for each baseline task with `--baseline` to `figure_code/build_difficulty_figure.py`. The release includes the baseline totals. Redrawing this plot also requires the original per-task file. [Difficulty plot](figures/scaling_difficulty.png)

## Files and folders

| Location | What it contains |
|:--|:--|
| [`code/phase2/`](code/phase2/) | Planner and executor code, task runners, and search programs |
| [`code/`](code/) | Model API client, agent populations, and experiments that exchange or repair agent parts |
| [`data/matrix_cells/`](data/matrix_cells/) | Task outcomes and costs for each planner–executor pair |
| [`data/evo_runs/`](data/evo_runs/) | Saved search runs, scores by generation, and file checksums |
| [`figure_code/`](figure_code/) | Scripts that check the data and draw figures |
| [`figures/`](figures/) | Diagrams and plots |

## License

The code is released under the MIT License. [License](LICENSE)
