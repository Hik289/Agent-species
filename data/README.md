# Data

Saved results behind every table and figure. Nothing here calls a model; [`figure_code/`](../figure_code/README.md) checks and redraws these files offline.

## ALFWorld model exchange

| Path | Contents |
|:--|:--|
| [`matrix_cells/`](matrix_cells/) | One file per planner→executor pairing, `n250_<planner>_<executor>.json`, for Opus, Sonnet, Haiku, and GPT-sol |
| [`baselines/`](baselines/) | Single-agent runs of Opus and Sonnet on the same tasks |
| [`matrix_cells_manifest.json`](matrix_cells_manifest.json) | SHA-256 of every pairing file |
| [`final_audit.json`](final_audit.json) | Totals recomputed from the per-task vectors |

Each result file lists the outcome of every task in a fixed order: `per_task` (1 if solved), `per_task_cost` (USD, failed attempts included), and `splits` (`seen` or `unseen`), together with the totals `SR` (success rate) and `CoP` (cost per success, USD). Thirteen pairings cover all 250 held-out tasks; the other three cover the 135 seen tasks.

## Agent populations

[`populations/rii_trajectory.csv`](populations/rii_trajectory.csv) gives the isolation index of every population at each assay checkpoint, and [`populations/k_clusters_trajectory.csv`](populations/k_clusters_trajectory.csv) the number of spectral clusters. A single-cluster partition has no between-cluster score, so its RII is recorded as zero.

| Run IDs | Population |
|:--|:--|
| `exp1_cell3_v17` | Positive control: three planted lineages with fixed strict interfaces |
| `exp1_cell3_v18`, `exp1_cell3_v19` | Hard interfaces with mild evolution |
| `exp1_5_high_migration` | Hard interfaces with high migration |
| `exp1_exp12` | Hard interfaces starting from two lineages in two niches |
| `exp7c_uniform` | Hard interfaces with uniform crossover |
| `exp1_cell3`, `exp1_cell3_v3_2`, `exp1_cell3_v4`, `exp1_cell3_v7`, `exp1_cell3_v15`, `exp1_cell3_v16`, `m5_anchor4` | Spontaneous variants |
| `exp2_b1`, `exp2_b3`, `exp2_b4`, `exp2_b5` | Soft-interface controls |
| `exp1_exp11` | Single niche (HotpotQA) |

## Synthetic populations

| Path | Contents |
|:--|:--|
| [`synthetic/load_sweep.json`](synthetic/load_sweep.json) | Hybrid load for interaction strengths 5–20% and genome sizes 4–32, averaged over 2,000 hybrids in each of ten landscapes, with the theory and the fitted strengths |
| [`synthetic/loss_predictors.json`](synthetic/loss_predictors.json) | Variance in hybrid loss explained by each distance between parents, over 1,770 pairs |
| [`synthetic/interventions.json`](synthetic/interventions.json) | Isolation index of an isolated population under five interventions applied after generation 12 |

## Repair checks

[`repair/overclaims.csv`](repair/overclaims.csv) gives, for each mismatch severity and naming condition, the share of edges whose adapter the agent reports as working although an executable check rejects it, with 95% cluster-bootstrap intervals over 120 candidates.

## Design search

[`evo_runs/`](evo_runs/) holds five saved design-search runs, their per-generation scores, and a manifest with checksums.
