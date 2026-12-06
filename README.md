<div align="center">

# Agent Species

### Compatibility and Isolation in Evolving Populations of LLM Agents

[![Python 3.9+](https://img.shields.io/badge/Python-3.9%2B-3776AB?logo=python&logoColor=white)](#-reproducing-the-results) [![Data released](https://img.shields.io/badge/Data-Released-1F4E79)](data/) [![Reproduce offline](https://img.shields.io/badge/Reproduce-No%20API%20calls-D2615C)](#-reproducing-the-results) [![MIT license](https://img.shields.io/badge/License-MIT-2E8B74)](LICENSE)

<p align="center">
  <a href="#-tldr"><b>TL;DR</b></a> &nbsp;·&nbsp;
  <a href="#-highlights"><b>Highlights</b></a> &nbsp;·&nbsp;
  <a href="#-epistatic-speciation-theory"><b>Epistatic Speciation Theory</b></a> &nbsp;·&nbsp;
  <a href="#-results"><b>Results</b></a> &nbsp;·&nbsp;
  <a href="#-reproducing-the-results"><b>Reproducing the Results</b></a> &nbsp;·&nbsp;
  <a href="#-citation"><b>Citation</b></a>
</p>

</div>

<p align="center">
  <img src="figures/overview.svg" width="100%" alt="Overview: agents from three niches share one LLM and evolve; crossing two lineages joins modules from different parents; the offspring assay scores the hybrids at every checkpoint and asks whether the population has split into species; hybrids under soft, strict, and evolving interfaces, and the model exchange; the main results of Epistatic Speciation Theory.">
</p>
<p align="center"><sub><b>Overview.</b> Agents from three niches share one LLM and evolve; crossing two lineages joins modules from different parents, and the offspring assay scores the hybrids at every checkpoint to decide whether the population has split into species. Lower row: hybrids under each kind of interface, and the model exchange. Bottom band: the main results of Epistatic Speciation Theory.</sub></p>

## 🔥 News

- **[2026-12-05]** 🚀 Recent commit: redrawn overview figure, Epistatic Speciation Theory, and every result with what explains it, together with the data and scripts that redraw each figure.

## 💡 TL;DR

AI agents are assembled from interchangeable parts, such as planners, memories, tools, and verifiers, and they are improved by keeping what works and recombining it, a process that increasingly resembles evolution. In nature, the same process eventually splits populations into species whose hybrids fail. **Do populations of LLM agents fragment in the same way?**

We define agent species through their offspring, measure them with an **offspring assay**, and develop **Epistatic Speciation Theory (EST)**, which predicts when recombination breaks agents. Because one foundation model reads every module, agents stay compatible even as they specialize: populations split only when interfaces are strictly enforced, and the split fades once the interfaces can evolve. *Interfaces, not niches, decide whether a population of agents stays recombinable.* Compatibility is also an asset: a strong model that plans, paired with a cheaper model from another vendor that acts, solves more ALFWorld tasks than the strong model alone at a fifth of its cost.

## ✨ Highlights

- **A measurable notion of agent species.** Species are defined by their offspring, not by their behavior. The offspring assay breeds pairs of agents, scores the hybrids on common tasks, and summarizes the scores with a reproductive isolation index and a partition into lineages.
- **A theory of hybrid failure.** EST shows that crossover pays exactly for the module interactions it breaks, that strict interfaces turn a broken interaction into outright failure, and that smooth fitness landscapes cannot isolate lineages.
- **When agents speciate.** In synthetic and evolving LLM-agent populations, detectable isolation requires hard interface incompatibility. Selection toward different niches never splits a population.
- **What compatibility buys.** Planning once beats routing, debate, and voting, and an expensive planner with a cheap cross-vendor executor beats the expensive model alone at a fifth of its cost.

## 🧬 Agent Species

An agent consists of $`L`$ modules, such as a planner, a memory, a tool router, and a verifier, which exchange messages over interfaces. Its genome $`g=(g_1,\dots,g_L)`$ lists the implementation of each module, for example a prompt, a memory schema, or a message format, and its fitness $`f(g)\in[0,1]`$ is its expected task quality. Crossover joins two parents $`a`$ and $`b`$ through a random mask $`Z`$: the hybrid $`a\otimes_Z b`$ takes module $`\ell`$ from $`b`$ if $`Z_\ell=1`$ and from $`a`$ otherwise.

**Compatibility and isolation.** The compatibility of two agents is the expected fitness of their hybrids, and the reproductive isolation index (RII) compares it with the geometric mean of the parents:

```math
K(a,b)=\mathbb{E}_Z\, f(a\otimes_Z b),
\qquad
\mathrm{RII}(a,b)=1-\frac{K(a,b)}{\sqrt{K(a,a)\,K(b,b)}} .
```

RII is zero when hybrids do as well as their parents, one when every hybrid fails, and negative when hybrids do better.

**Species.** Following the biological species concept, groups of a population are species over a period of generations if they are (i) *compatible* within, (ii) *isolated* between, with clearly positive RII, (iii) *persistent* at every checkpoint, and (iv) *divergent* in niche or module combination. Behavioral diversity establishes at most (iv), and separate ancestry none of the four, so species must be measured through offspring.

**The offspring assay.**

1. Sample pairs of agents and breed three hybrids per pair.
2. Score every hybrid on the same tasks by raw task quality, apart from selection.
3. Average the scores into a compatibility matrix $`K`$ over the population.
4. Partition the agents into lineages by spectral clustering, choosing their number by the eigengap.
5. Compute RII between lineages and check the four criteria of a species.

**Soft and strict interfaces.** A hybrid joins modules that were not built together. A *soft* interface passes a mismatched message to the shared model, which may interpret it, so the hybrid still runs; a *strict* interface validates the message type and rejects the mismatch, so the hybrid fails. Typed tool calls are strict, free-text plans soft.

## 📐 Epistatic Speciation Theory

Population genetics traces hybrid failure to epistasis, the interaction of genes whose joint effect differs from the sum of their parts. EST models an agent's fitness as a sum of module terms and interface terms, and assumes that crossover is balanced. Crossover breaks an interface $`e`$ with probability $`m_e`$, and each break costs $`\delta_e`$, the advantage of each parent's own pairing over the mixed ones; a positive cost is a Dobzhansky–Muller incompatibility (DMI). The **hybrid load** $`\Lambda=\sum_e m_e\delta_e`$ adds up these costs, and $`\bar f`$ and $`\tilde f`$ denote the arithmetic and geometric mean fitness of the parents.

| | Result | Statement | What it means |
|:--|:--|:--|:--|
| **Theorem&nbsp;1** | Isolation is hybrid load | $`K(a,b)=\bar f-\Lambda`$ and $`\mathrm{RII}(a,b)\le\Lambda/\tilde f`$ | Crossover pays exactly for the interactions it breaks |
| **Corollary&nbsp;1** | Snowball threshold | $`\mathrm{RII}(a,b)=\mu L(L-1)/(2\bar f)`$ | Isolation sets in abruptly as agents grow |
| **Theorem&nbsp;2** | Soft and strict interfaces | $`\mathrm{RII}\le\varepsilon\,\lvert\partial Q\rvert/\tilde f`$ versus $`\mathrm{RII}=1`$ | Strict checks isolate completely |
| **Theorem&nbsp;3** | Smooth landscapes | $`f`$ concave $`\Rightarrow\mathrm{RII}(a,b)\le 0`$ | No isolation without sharp interactions |
| **Proposition&nbsp;1** | Specialization alone | hybrid deficit $`c/4`$ under a common test | Niches alone do not isolate |

Corollary 1 assumes that every pair of modules interacts and that the parents are equally fit. The theory makes three testable predictions: hybrid loss tracks the load and crosses a given level at a sharp genome size; barriers live in the interfaces; and ecological specialization alone does not isolate.

## 📊 Results

### Theory meets data

<p align="center">
  <img src="figures/synthetic_populations.png" width="100%" alt="Synthetic populations: hybrid load against genome size, predictors of hybrid loss, and interventions on an isolated population.">
</p>
<p align="center"><sub><b>Synthetic populations.</b> (a) Hybrid load against genome size <i>L</i> for four interaction strengths α: simulation (dots) and Theorem 1 (lines). (b) Variance in hybrid loss explained by each distance between the parents, over 1,770 pairs. (c) Isolation index around an intervention after generation 12; the band spans the unchanged run and four partial edits.</sub></p>

In populations whose incompatibilities are known, the measured load follows the quadratic snowball: every added module interacts with those already present, so the number of interactions a cross can sever grows with the square of the genome size, and stronger interactions only steepen the same parabola. Fits recover every interaction strength ($`\hat\alpha`$ of 4.8, 9.8, 14.9, and 19.9% for $`\alpha`$ of 5, 10, 15, and 20%), and the predicted threshold, which tells a designer how large a genome can grow before isolation becomes detectable, lies within two modules of the observed one.

Distances between the parents' modules explain nearly all of the variation in hybrid loss, whereas distances between their behaviors or niches explain little: agents that behave differently can still carry compatible modules, so behavioral diversity is a poor guide to isolation. More gene flow and partial edits leave an existing barrier intact, because isolation grows with the load and neither removes the incompatible pairs; removing every DMI dissolves the barrier by the next assay.

### Only fixed hard interfaces keep a barrier

<p align="center">
  <img src="figures/population_isolation.png" width="100%" alt="Isolation index of the six hard-interface populations at saved checkpoints.">
</p>
<p align="center"><sub><b>Isolation index of the six hard-interface populations.</b> Filled markers: two or more spectral clusters; open markers: one cluster, with RII recorded as zero. Gray band: the twelve controls.</sub></p>

<div align="center">

| Population (runs) | Interfaces | Peak RII | Barrier | Passed |
|:--|:--:|:--:|:--:|:--:|
| Spontaneous variants (7) | soft | 0.00 | none | 0/12 |
| Soft controls (4) | soft | 0.00 | none | 0/12 |
| Single niche (1) | soft | 0.00 | none | 0/12 |
| Evolving (5) | hard | 0.90–1.00 | transient | 6–9/12 |
| **Fixed (1)** | hard | **1.00** | **persistent** | **9/12** |

</div>

Agents evolve in three niches: PlanBench Blocksworld for planning, LoCoMo for long-term memory, and HotpotQA for multi-hop retrieval QA. Selection toward different niches never splits a population, not even under six interventions designed to push lineages apart: lineages that never meet during evolution still produce working hybrids, because the shared model can read the messages that pass between their modules. A specialized hybrid mixes two strategies and loses part of its score, but it still runs.

A planted barrier between strictly typed lineages is found at every checkpoint, so a single cluster reflects offspring that work rather than an insensitive assay; the strict check rejects a mismatched message before the shared model can read it, and every cross that severs a typed edge fails. Once the interfaces may evolve, every barrier fades between generations 15 and 30: migration carries modules across lineages, type drift keeps altering the type suffixes, and an edge whose two suffixes match runs again. *Passed* counts the twelve threshold settings of the post-hoc cluster checks under which some group passes.

### Agents cannot judge compatibility

<p align="center">
  <img src="figures/repair_overclaims.png" width="48%" alt="Share of mismatched edges whose adapter the agent reports as working although an executable check rejects it.">
</p>
<p align="center"><sub><b>Over-claimed repairs.</b> Share of mismatched edges whose adapter the agent reports as working although an executable check rejects it, by severity of the mismatch (120 candidates per bar; 95% intervals).</sub></p>

Since a shared model can often repair a mismatched message, one might simply ask agents whether two modules fit. For genuine incompatibilities every proposed adapter fails an executable check, yet agents claim success for most edges, and masking the type names raises over-claims at every severity. Compatibility must therefore be measured by executing offspring, which is exactly what the assay does.

### Compatibility pays off

<p align="center">
  <img src="figures/model_exchange.png" width="100%" alt="Success against cost per success on 250 held-out ALFWorld tasks, and success of all sixteen planner-executor pairings.">
</p>
<p align="center"><sub><b>Model exchange on ALFWorld.</b> (a) Success against cost per success on the 250 held-out tasks for thirteen planner→executor pairings and two single agents, with 95% intervals for the two shown in bold. (b) Success (%) of all sixteen pairings on the 135 seen tasks, with planner (row) and executor (column) means; frames mark cross-vendor pairs.</sub></p>

Because modules stay compatible, models from different vendors can share one workflow. A planner writes one strategy at the start of an episode, and an executor follows it with the current observation, the admissible commands, and recent outcomes. The models are recorded as Opus, Sonnet, Haiku, and GPT-sol; cost per success is the spend on all episodes, failures included, divided by the number of tasks solved.

<div align="center">

| | Success (%) ↑ | Cost per success (¢) ↓ |
|:--|:--:|:--:|
| *Coordination: Opus in every role, 135 seen tasks* | | |
| Single agent | 88.1 | 25.5 |
| Router ([RouteLLM](https://arxiv.org/abs/2406.18665)) | 80.7 | 34.1 |
| Debate ([multi-agent debate](https://proceedings.mlr.press/v235/du24e.html)) | 79.3 | 42.1 |
| Voting ([self-consistency](https://openreview.net/forum?id=1PL1NIMMrw)) | 74.8 | 52.6 |
| Replanning | 89.6 | 28.6 |
| **Plan once (ours)** | **95.6** | **22.8** |
| *Model exchange: 250 held-out tasks* | | |
| Single Opus | 86.4 | 26.9 |
| GPT-sol → GPT-sol | 74.8 | **5.2** |
| Opus → Opus | **95.2** | 22.6 |
| **Opus → GPT-sol (ours)** | 91.2 | 5.3 |

</div>

Planning once is both the most accurate and the cheapest coordination rule we tested: one plan gives the executor a consistent goal for the whole episode, whereas rules that consult models at every turn pay for each call and end up less accurate. With a cheap executor from another vendor, an Opus planner solves significantly more held-out tasks than single Opus (exact McNemar test, *p* < 0.05) at a fifth of its cost per success, and it lies on the Pareto front that single Opus misses. The planner runs once per episode and the executor at every turn, so the executor dominates the bill while the plan carries much of the judgment: expensive models pay off in the role that runs once.

The executor moves success more than the planner, because it acts at every turn and its mistakes accumulate over an episode, yet an Opus plan gives every executor its best score. All gains come from the costliest quarter of episodes, the long episodes in which a single agent most often fails.

<div align="center">

| Configuration | Success (%) ↑ | Change (points) |
|:--|:--:|:--:|
| *The plan: Opus in both roles* | | |
| No planner (single agent) | 88.1 | 0.0 |
| Empty plan | 87.4 | −0.7 |
| **Real plan (ours)** | **94.1** | **+5.9** |
| *The context: degraded single Opus* | | |
| Nothing restored | 59.3 | 0.0 |
| History restored | 56.3 | −3.0 |
| Full context restored | 60.0 | +0.7 |
| Both restored | **87.4** | +28.1 |

</div>
<p align="center"><sub><b>Ablations on the 135 seen tasks.</b> Top: a single agent and pipelines with an empty or a real plan. Bottom: a degraded single agent with its action history, its full context, or both restored. Change: difference from the first row of each block.</sub></p>

A planner that writes an empty strategy performs like no planner at all, so the gain comes from the content of the plan rather than from the extra stage. In a degraded single-agent harness, restoring both the action history and the full context recovers nearly all of the lost accuracy, whereas either alone does not: the history tells the executor what it has already tried, and the full context keeps the whole strategy in view.

## 🧪 Reproducing the Results

Everything below runs offline from the released results; no API keys are needed.

```bash
git clone https://github.com/Hik289/Agent-species.git
cd Agent-species
python3 -m venv .venv && source .venv/bin/activate
python -m pip install numpy matplotlib

python figure_code/audit_draft.py          # verify checksums and recompute the headline numbers
python figure_code/make_figures.py         # redraw every data figure into figures/
```

The audit checks the SHA-256 of every saved result, confirms task counts, and prints the headline comparison:

```text
Checked 16 planner–executor pairs and five saved search runs.
Single Opus      216/250   26.9¢ per success
Opus → GPT-sol   228/250    5.3¢ per success
GPT-sol → Opus   232/250   23.3¢ per success
Opus → Opus      238/250   22.6¢ per success
```

| Figure | Script | Data |
|:--|:--|:--|
| Overview | [`figure_code/overview/clean_artwork.py`](figure_code/overview/clean_artwork.py), [`typeset_overview.py`](figure_code/overview/typeset_overview.py) | [`figure_code/overview/artwork_raw.png`](figure_code/overview/artwork_raw.png) |
| Synthetic populations | [`figure_code/make_figures.py`](figure_code/make_figures.py) | [`data/synthetic/`](data/synthetic/) |
| Isolation of the populations | [`figure_code/make_figures.py`](figure_code/make_figures.py) | [`data/populations/`](data/populations/) |
| Over-claimed repairs | [`figure_code/make_figures.py`](figure_code/make_figures.py) | [`data/repair/`](data/repair/) |
| Model exchange | [`figure_code/make_figures.py`](figure_code/make_figures.py) | [`data/matrix_cells/`](data/matrix_cells/), [`data/baselines/`](data/baselines/) |

The overview is an illustration in a hand-drawn style: [`clean_artwork.py`](figure_code/overview/clean_artwork.py) removes its lettering, and [`typeset_overview.py`](figure_code/overview/typeset_overview.py) sets every label as selectable vector text, which needs XeLaTeX with the [Kalam](https://fonts.google.com/specimen/Kalam) and STIX Two fonts. More plots and the full list of scripts are in [`figure_code/`](figure_code/README.md).

**Running new experiments.** The experiment code in [`code/`](code/README.md) needs the benchmark datasets ([ALFWorld](https://alfworld.github.io/), [PlanBench](https://github.com/karthikv792/LLMs-Planning), [LoCoMo](https://snap-research.github.io/locomo/), [HotpotQA](https://hotpotqa.github.io/)), model API access, and the packages in [`code/requirements.txt`](code/requirements.txt). Copy [`.env.example`](.env.example) to `.env` and fill in the variables your run needs.

## 📁 Repository Layout

```text
Agent-species/
├── code/                   experiment code: populations, crossover, offspring assay, repair tests
│   └── phase2/             planner–executor workflow, coordination baselines, design search
├── data/
│   ├── matrix_cells/       per-task ALFWorld outcomes and costs of all sixteen planner→executor pairs
│   ├── baselines/          single-agent runs on the same 250 held-out tasks
│   ├── populations/        isolation index and cluster count of every population at each checkpoint
│   ├── synthetic/          load sweep, predictors of hybrid loss, and interventions
│   ├── repair/             over-claimed repairs with cluster-bootstrap intervals
│   └── evo_runs/           saved design-search runs with checksums
├── figure_code/            audit and plotting scripts; overview/ typesets the overview figure
└── figures/                every figure as a vector PDF, with the SVG or PNG copy shown in this README
```

Each data folder is described in [`data/README.md`](data/README.md).

## 📝 Citation

If you find this work useful, please cite:

```bibtex
@misc{song2026agentspecies,
  title        = {Agent Species: Compatibility and Isolation in Evolving Populations of {LLM} Agents},
  author       = {Song, Xinyuan},
  year         = {2026},
  howpublished = {\url{https://github.com/Hik289/Agent-species}}
}
```

## 🙏 Acknowledgements

We thank the authors of [ALFWorld](https://alfworld.github.io/), [PlanBench](https://github.com/karthikv792/LLMs-Planning), [LoCoMo](https://snap-research.github.io/locomo/), and [HotpotQA](https://hotpotqa.github.io/) for releasing their benchmarks.

## 📜 License

The code is released under the [MIT License](LICENSE).
