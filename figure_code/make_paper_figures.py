#!/usr/bin/env python3
"""Redraw the data figures of the paper from the released results.

Inputs (all under data/):
  synthetic/load_sweep.json        hybrid load against genome size (Figure 2a, Table 2)
  synthetic/loss_predictors.json   variance in hybrid loss explained by each distance (Figure 2b)
  synthetic/interventions.json     interventions on an isolated population (Figure 2c)
  populations/rii_trajectory.csv, populations/k_clusters_trajectory.csv
                                   isolation index and cluster count per checkpoint (Figure 3)
  repair/overclaims.csv            over-claimed repairs with cluster-bootstrap intervals (Figure 4)
  matrix_cells/, baselines/        per-task ALFWorld outcomes and costs (Figure 5)
The ablation aggregates of Figure 6 are written below; the logs store only aggregates.

Outputs (vector PDF and PNG preview) in figures/:
  synthetic_populations, population_isolation, repair_overclaims, model_exchange, ablations

Every figure is laid out in absolute inches at the width at which the paper prints it
(ACL text width 6.30 in, column width 3.03 in), so the type appears at its nominal size.

    python figure_code/make_paper_figures.py
"""
import csv
import glob
import json
import os
from collections import defaultdict

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.transforms import Bbox
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.normpath(os.path.join(HERE, "../data"))
OUT = os.path.normpath(os.path.join(HERE, "../figures"))

# ---------------------------------------------------------------- style
INK = "#1F2D3A"
AXIS = "#8C98A4"
GRID = "#EDF0F3"
GRAY = "#B9C1C9"
MID = "#7D8A97"
NAVY = "#1F4E79"
BLUE = "#3474B0"
SKY = "#9EC1E3"
CORAL = "#D2615C"
ROSE = "#EBA6A2"
RAMP = ["#A9C6E4", "#6F9DCC", "#3B76B2", "#1F4E79"]
RAMP_TXT = ["#6F9DCC", "#4F86BE", "#3B76B2", "#1F4E79"]

# Type: STIX Two (the face of the overview figure, close to the Times body text).
# Falls back to the STIX fonts bundled with matplotlib when STIX Two is not installed.
def _serif():
    found = glob.glob("/usr/local/texlive/*/texmf-dist/fonts/opentype/public/stix2-otf/STIXTwoText-*.otf")
    found += glob.glob("/usr/share/texlive/texmf-dist/fonts/opentype/public/stix2-otf/STIXTwoText-*.otf")
    found += glob.glob(os.path.expanduser("~/Library/Fonts/STIXTwoText*")) + glob.glob("/Library/Fonts/STIXTwoText*")
    for f in found:
        font_manager.fontManager.addfont(f)
    names = {f.name for f in font_manager.fontManager.ttflist}
    return "STIX Two Text" if "STIX Two Text" in names else "STIXGeneral"


plt.rcParams.update({
    "font.family": _serif(),
    "mathtext.fontset": "stix",
    "font.size": 8.2,
    "axes.labelsize": 8.4,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.8,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": AXIS,
    "axes.linewidth": 0.6,
    "xtick.color": AXIS,
    "ytick.color": AXIS,
    "xtick.labelcolor": INK,
    "ytick.labelcolor": INK,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.size": 2.4,
    "ytick.major.size": 2.4,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "axes.labelpad": 2.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "axes.grid.axis": "y",
    "grid.color": GRID,
    "grid.linewidth": 0.6,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "legend.handletextpad": 0.5,
    "legend.borderaxespad": 0.2,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "savefig.facecolor": "white",
})
FULL_W = 455.24 / 72.27   # ACL \textwidth in inches
COL_W = 219.08 / 72.27    # ACL \columnwidth in inches
TITLE_SIZE = 8.8


class Canvas:
    """Figure with axes placed in absolute inches (origin bottom left)."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w, h))

    def ax(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, y / self.h, w / self.w, h / self.h], **kw)

    def title(self, x, y, letter, text):
        t = self.fig.text(x / self.w, y / self.h, f"({letter})", fontsize=TITLE_SIZE,
                          fontweight="bold", color=INK, ha="left", va="baseline")
        self.fig.text((x + 0.21) / self.w, y / self.h, text, fontsize=TITLE_SIZE,
                      fontweight="bold", color=INK, ha="left", va="baseline")
        return t

    def text(self, x, y, s, **kw):
        return self.fig.text(x / self.w, y / self.h, s, **kw)

    def save(self, name, pad_bottom=0.06):
        box = Bbox([[0, -pad_bottom], [self.w, self.h]])
        for ext in ("pdf", "png"):
            self.fig.savefig(os.path.join(OUT, f"{name}.{ext}"),
                             dpi=300 if ext == "png" else None, bbox_inches=box,
                             metadata={"Creator": "matplotlib", "Title": name} if ext == "pdf" else None)
        plt.close(self.fig)
        print("wrote", name)


def rows_csv(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------- Figure 2: theory
def fig_theory():
    exp5 = json.load(open(f"{DATA}/synthetic/load_sweep.json"))
    exp6 = json.load(open(f"{DATA}/synthetic/interventions.json"))["results_per_condition"]
    corr = json.load(open(f"{DATA}/synthetic/loss_predictors.json"))

    cv = Canvas(FULL_W, 1.66)
    yb, hh = 0.34, 1.04
    ty = yb + hh + 0.15

    # (a) load against genome size: simulation (dots) and Theorem 1 (lines)
    ax = cv.ax(0.40, yb, 1.60, hh)
    cv.title(0.02, ty, "a", "Hybrid load vs. genome size")
    Ld = np.linspace(2.0, 32.0, 240)
    for col, tcol, (key, sw) in zip(RAMP, RAMP_TXT, exp5["all_sweeps"].items()):
        a_ = sw["alpha_true"]
        L = np.array([p["L"] for p in sw["sweep"]], float)
        obs = np.array([p["L_AB_mean"] for p in sw["sweep"]])
        pred = np.array([p["L_AB_predicted_thm4_quadratic"] for p in sw["sweep"]])
        assert np.allclose(pred, 0.05 * a_ * L * (L - 1) / 2)
        ax.plot(Ld, 0.05 * a_ * Ld * (Ld - 1) / 2, "-", color=col, lw=1.15, zorder=2,
                solid_capstyle="round")
        ax.scatter(L, obs, s=15, color=col, edgecolor="white", linewidth=0.55, zorder=3)
        ax.text(33.3, 0.05 * a_ * 32 * 31 / 2, fr"$\alpha={100 * a_:.0f}\%$", fontsize=7.6,
                color=tcol, va="center", ha="left")
    ax.set_xlim(0, 41.5)
    ax.set_xticks([8, 16, 24, 32])
    ax.set_ylim(-0.2, 5.4)
    ax.set_yticks([0, 2, 4])
    ax.set_xlabel("Genome size $L$")
    ax.set_ylabel(r"Hybrid load $\Lambda$")
    ax.legend(handles=[Line2D([], [], marker="o", ls="", ms=3.8, color=MID, mec="white", mew=0.45,
                              label="simulation"),
                       Line2D([], [], ls="-", lw=1.15, color=MID, label="theory")],
              loc="upper left", handlelength=1.5, labelspacing=0.3, borderaxespad=0.1)

    # (b) share of the variance in hybrid loss explained by each distance
    ax = cv.ax(2.90, yb, 1.08, hh)
    cv.title(2.20, ty, "b", "Predictors of hybrid loss")
    feats = [("d_genome", "Genome", NAVY), ("L_epi", "Epistatic load", NAVY),
             ("d_interface", "Interfaces", NAVY), ("d_behavior", "Behavior", GRAY),
             ("d_niche", "Niche", GRAY)]
    ys = [4.6, 3.6, 2.6, 1.0, 0.0]
    for yi, (k, lab, col) in zip(ys, feats):
        v = corr["single_R2"][k]
        ax.plot([0, v], [yi, yi], color=col, lw=1.7, solid_capstyle="butt", zorder=2)
        ax.scatter([v], [yi], s=28, color=col, edgecolor="white", linewidth=0.6, zorder=3)
        ax.text(v + 0.06, yi, f"{v:.2f}", va="center", ha="left", fontsize=7.6,
                color=INK if col == NAVY else MID)
    ax.axhline(1.8, color="#DDE2E8", lw=0.7, zorder=1)
    ax.set_yticks(ys)
    ax.set_yticklabels([f[1] for f in feats])
    for t, f in zip(ax.get_yticklabels(), feats):
        t.set_color(INK if f[2] == NAVY else MID)
    ax.tick_params(axis="y", length=0)
    ax.set_xlim(0, 1.24)
    ax.set_xticks([0, 0.5, 1.0])
    ax.set_xticklabels(["0", "0.5", "1"])
    ax.set_ylim(-0.6, 5.2)
    ax.set_xlabel(r"Variance explained, $R^2$")
    ax.grid(False)
    ax.spines["left"].set_visible(False)

    # (c) interventions on an isolated population after generation 12
    ax = cv.ax(4.62, yb, 1.64, hh)
    cv.title(4.30, ty, "c", "Interventions")
    keep = ["stable", "increase_migration", "lower_budget", "remove_niche", "add_niche"]
    gens = np.array([e["gen"] for e in exp6["stable"]["species_log"]], float)
    R = np.array([[e["rii"] for e in exp6[k]["species_log"]] for k in keep])
    rem = np.array([e["rii"] for e in exp6["standardize_interfaces"]["species_log"]])
    assert np.allclose(R[:, gens < 12], R[0, gens < 12]) and np.allclose(rem[gens < 12], R[0, gens < 12])
    t_c = int(exp6["stable"]["T"]) // 2 + 0.5            # change applied after generation 12
    v_c = float(np.interp(t_c, gens, R[0]))              # common state at the change
    pre, post = gens < t_c, gens > t_c
    px = np.r_[t_c, gens[post]]
    ax.axvspan(t_c, 26.8, color="#F4F6F8", lw=0, zorder=0)
    ax.fill_between(px, np.r_[v_c, R[:, post].min(0)], np.r_[v_c, R[:, post].max(0)],
                    color=SKY, alpha=0.55, lw=0, zorder=1)
    ax.plot(px, np.r_[v_c, rem[post]], "-", color=CORAL, lw=1.6, zorder=3)
    ax.scatter(gens[post], rem[post], s=15, color=CORAL, edgecolor="white", linewidth=0.5, zorder=4)
    ax.plot(np.r_[gens[pre], t_c, gens[post]], np.r_[R[0, pre], v_c, R[0, post]], "-",
            color=NAVY, lw=1.25, zorder=4)
    ax.scatter(gens, R[0], s=13, color=NAVY, edgecolor="white", linewidth=0.5, zorder=5)
    ax.axvline(t_c, color=AXIS, lw=0.7, ls=(0, (2, 1.6)), zorder=2)
    ax.text(t_c + 0.7, 1.0, "intervention", fontsize=7.4, color=MID, va="top", ha="left",
            style="italic")
    ax.text(26.3, 0.57, "unchanged or\npartial edits", fontsize=7.4, color=NAVY,
            va="top", ha="right", linespacing=1.0)
    ax.text(26.3, 0.07, "all DMIs\nremoved", fontsize=7.4, color=CORAL, va="bottom", ha="right",
            linespacing=1.0)
    ax.set_xlim(0, 26.8)
    ax.set_ylim(-0.05, 1.04)
    ax.set_xticks([0, 10, 20])
    ax.set_yticks([0, 0.5, 1.0])
    ax.set_yticklabels(["0", "0.5", "1"])
    ax.set_xlabel("Generation")
    ax.set_ylabel("RII")
    cv.save("synthetic_populations")


# ---------------------------------------------------------------- Figure 3: population RII strip
HARD = [("exp1_cell3_v17", "Positive control"),
        ("exp1_cell3_v18", "Mild evolution A"),
        ("exp1_cell3_v19", "Mild evolution B"),
        ("exp1_5_high_migration", "High migration"),
        ("exp1_exp12", "Two-niche seed"),
        ("exp7c_uniform", "Uniform crossover")]


def fig_population():
    rii = defaultdict(dict)
    for r in rows_csv(f"{DATA}/populations/rii_trajectory.csv"):
        rii[r["variant"]][int(r["gen"])] = float(r["RII_mean"])
    kc = defaultdict(dict)
    for r in rows_csv(f"{DATA}/populations/k_clusters_trajectory.csv"):
        kc[r["variant"]][int(r["gen"])] = int(r["K_clusters"])
    hard = {k for k, _ in HARD}
    controls = sorted(v for v in rii if v not in hard)
    assert len(controls) == 12, controls
    assert all(val == 0.0 for v in controls for val in rii[v].values())

    cv = Canvas(FULL_W, 1.36)
    left, gap, yb, hh = 0.34, 0.085, 0.32, 0.62
    w = (FULL_W - left - 0.03 - 5 * gap) / 6
    xs = [left + i * (w + gap) for i in range(6)]
    for i, (key, name) in enumerate(HARD):
        col = NAVY if i == 0 else CORAL
        ax = cv.ax(xs[i], yb, w, hh)
        ax.axhspan(-0.035, 0.035, color=GRAY, alpha=0.45, lw=0, zorder=1)
        gens = sorted(rii[key])
        vals = [rii[key][g] for g in gens]
        ax.plot(gens, vals, "-", color=col, lw=1.35, zorder=2)
        for g, v in zip(gens, vals):
            split = kc[key][g] >= 2
            ax.scatter(g, v, s=17, zorder=3, linewidth=0.9,
                       facecolor=col if split else "white", edgecolor=col)
        ax.set_xlim(2, 33)
        ax.set_ylim(-0.1, 1.12)
        ax.set_xticks([5, 15, 25])
        ax.set_yticks([0, 0.5, 1.0])
        if i == 0:
            ax.set_yticklabels(["0", "0.5", "1"])
            ax.set_ylabel("RII", labelpad=1.5)
        else:
            ax.set_yticklabels([])
            ax.tick_params(axis="y", length=0)
        ax.text(0.5, 1.07, name, transform=ax.transAxes, fontsize=7.8, style="italic",
                color=INK, ha="center", va="bottom")
        if i == 0:
            ax.text(31.5, 0.52, "split", fontsize=7.0, color=MID, ha="right", va="center")
            ax.scatter([33.6], [0.52], s=13, facecolor=MID, edgecolor=MID, linewidth=0.8, clip_on=False)
            ax.text(31.5, 0.30, "one cluster", fontsize=7.0, color=MID, ha="right", va="center")
            ax.scatter([33.6], [0.30], s=13, facecolor="white", edgecolor=MID, linewidth=0.8, clip_on=False)
            ax.text(31.5, 0.10, "controls", fontsize=7.0, color=MID, ha="right", va="center")
            ax.add_patch(Rectangle((32.4, 0.07), 2.4, 0.06, color=GRAY, alpha=0.8, lw=0, clip_on=False))
    # group headers: fixed versus evolving interfaces
    hy = yb + hh + 0.27
    cv.text(xs[0] + w / 2, hy, "Fixed interfaces", fontsize=8.8, fontweight="bold", color=NAVY,
            ha="center", va="baseline")
    mid = (xs[1] + xs[5] + w) / 2
    cv.text(mid, hy, "Evolving interfaces", fontsize=8.8, fontweight="bold", color=CORAL,
            ha="center", va="baseline")
    ly = hy - 0.05
    for x0, x1, c in [(xs[0] + 0.04, xs[0] + w - 0.04, NAVY), (xs[1] + 0.04, xs[5] + w - 0.04, CORAL)]:
        cv.fig.add_artist(Line2D([x0 / cv.w, x1 / cv.w], [ly / cv.h, ly / cv.h], color=c, lw=0.8,
                                 alpha=0.55, transform=cv.fig.transFigure))
    cv.text(mid, 0.035, "Generation", ha="center", va="bottom", fontsize=8.4)
    cv.text(xs[0] + w / 2, 0.035, "Generation", ha="center", va="bottom", fontsize=8.4)
    cv.save("population_isolation")


# ---------------------------------------------------------------- Figure 5: model exchange
NAMES = {"opus": "Opus", "sonnet": "Sonnet", "haiku": "Haiku", "sol": "GPT-sol"}


def load_cells():
    rng = np.random.default_rng(0)
    cells = {}
    files = sorted(glob.glob(f"{DATA}/matrix_cells/n250_*.json")) + \
        sorted(glob.glob(f"{DATA}/baselines/n250_single-*.json"))
    for f in files:
        d = json.load(open(f))
        key = os.path.basename(f)[5:-5]
        s = np.array(d["per_task"], float)
        c = np.array(d["per_task_cost"], float)
        n = len(s)
        idx = rng.integers(0, n, (4000, n))
        srb = s[idx].mean(1)
        copb = c[idx].sum(1) / np.maximum(s[idx].sum(1), 1)
        cells[key] = dict(n=n, s=s, c=c, sr=s.mean(), cop=c.sum() / s.sum(),
                          sr_ci=np.percentile(srb, [2.5, 97.5]),
                          cop_ci=np.percentile(copb, [2.5, 97.5]),
                          splits=d.get("splits"))
    return cells


def pareto(points):
    pts = sorted(points)
    front, best = [], -1
    for c, s, k in pts:
        if s > best:
            front.append((c, s, k))
            best = s
    return front


def fig_model_exchange():
    cells = load_cells()
    cv = Canvas(FULL_W, 1.94)
    yb, hh = 0.36, 1.30
    ty = yb + hh + 0.16

    # (a) success against cost per success on the 250 held-out tasks
    AR = r"$\rightarrow$"
    ax = cv.ax(0.42, yb, 2.66, hh)
    cv.title(0.02, ty, "a", "Success against cost on 250 held-out tasks")
    full = {k: v for k, v in cells.items() if v["n"] == 250}
    front = pareto([(100 * v["cop"], v["sr"], k) for k, v in full.items()])
    fx = [f[0] for f in front]
    fy = [f[1] * 100 for f in front]
    ax.step(fx + [45], fy + [fy[-1]], where="post", color=GRAY, lw=0.9, ls=(0, (3, 2)), zorder=1)
    key = {"single-opus": (INK, "s", 30), "single-sonnet": (INK, "s", 20),
           "opus_sol": (CORAL, "*", 120), "opus_opus": (BLUE, "o", 28), "sol_sol": (BLUE, "o", 28)}
    for k, v in full.items():
        if k in key:
            continue
        ax.scatter(100 * v["cop"], v["sr"] * 100, s=15, color=GRAY, edgecolor="white", linewidth=0.5, zorder=2)
    for k in ["single-opus", "opus_sol"]:
        v = cells[k]
        x, y = 100 * v["cop"], v["sr"] * 100
        col = key[k][0]
        ax.errorbar(x, y, yerr=[[y - v["sr_ci"][0] * 100], [v["sr_ci"][1] * 100 - y]],
                    xerr=[[x - 100 * v["cop_ci"][0]], [100 * v["cop_ci"][1] - x]],
                    fmt="none", ecolor=col, elinewidth=0.7, alpha=0.45, zorder=2, capsize=0)
    for k, (col, mk, sz) in key.items():
        v = cells[k]
        ax.scatter(100 * v["cop"], v["sr"] * 100, marker=mk, s=sz, color=col, edgecolor="white",
                   linewidth=0.6, zorder=5)
    labels = {"opus_sol": (f"Opus{AR}GPT-sol (ours)", (5, 8.5), "center", CORAL, "bold"),
              "opus_opus": (f"Opus{AR}Opus", (-6, 2.5), "right", BLUE, "normal"),
              "single-opus": ("Single Opus", (7, 0), "left", INK, "bold"),
              "sol_sol": (f"GPT-sol{AR}GPT-sol", (6, -4), "left", BLUE, "normal"),
              "single-sonnet": ("Single Sonnet", (6, -1), "left", INK, "normal")}
    for k, (txt, off, ha, col, fw) in labels.items():
        v = cells[k]
        ax.annotate(txt, (100 * v["cop"], v["sr"] * 100), xytext=off, textcoords="offset points",
                    ha=ha, va="center", fontsize=7.8, color=col, fontweight=fw, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.05", fc="white", ec="none", alpha=0.85))
    a, b = cells["single-opus"], cells["opus_sol"]
    arr = FancyArrowPatch((100 * a["cop"] * 0.90, a["sr"] * 100 - 0.6), (100 * b["cop"] * 1.12, b["sr"] * 100 - 0.8),
                          arrowstyle="-|>", mutation_scale=7.5, color=CORAL, lw=0.9,
                          connectionstyle="arc3,rad=-0.25", zorder=4)
    ax.add_patch(arr)
    ax.text(26.2, 78.0, "5" + r"$\times$" + " cheaper,\nmore accurate", fontsize=7.6, color=CORAL,
            ha="center", va="center", linespacing=1.0, style="italic")
    ax.set_xscale("log")
    ax.set_xlim(2.7, 45)
    ax.set_xticks([3, 5, 10, 20, 40])
    ax.set_xticklabels(["3", "5", "10", "20", "40"])
    ax.minorticks_off()
    ax.set_ylim(62, 100)
    ax.set_yticks([65, 75, 85, 95])
    ax.set_xlabel("Cost per success (¢, log scale)")
    ax.set_ylabel("Success (%)")
    ax.legend(handles=[Line2D([], [], color=GRAY, ls=(0, (3, 2)), lw=0.9, label="Pareto front"),
                       Line2D([], [], marker="o", ls="", ms=4.0, color=GRAY, mec="white", mew=0.5,
                              label="other pairings")],
              loc="lower right", handlelength=1.6, labelspacing=0.3, borderaxespad=0.15)

    # (b) role matrix on the 135 seen tasks, with planner and executor means
    roles = ["opus", "sonnet", "haiku", "sol"]
    M = np.zeros((4, 4))
    for i, p in enumerate(roles):
        for j, e in enumerate(roles):
            v = cells[f"{p}_{e}"]
            mask = np.array([sp == "seen" for sp in v["splits"]])
            assert mask.sum() == 135
            M[i, j] = v["s"][mask].mean() * 100
    cw, ch = 0.40, 0.27
    x0 = 4.02
    y0 = yb
    ax = cv.ax(x0, y0, 4.95 * cw, 4.95 * ch)
    cv.title(3.42, ty, "b", "Success (%) by role (135 seen tasks)")
    cmap = LinearSegmentedColormap.from_list("b", ["#F6F9FC", "#CFE0F1", "#86B0DA", "#3A73AE"])
    ax.imshow(M, cmap=cmap, vmin=60, vmax=97, aspect="auto", extent=(-0.5, 3.5, 3.5, -0.5))
    for i in range(4):
        for j in range(4):
            val = M[i, j]
            ax.text(j, i, f"{val:.1f}", ha="center", va="center", fontsize=7.8,
                    color="white" if val > 89 else INK)
    for (i, j) in [(0, 3), (3, 0)]:
        ax.add_patch(Rectangle((j - 0.46, i - 0.46), 0.92, 0.92, fill=False, ec=CORAL, lw=1.3, zorder=4))
    ax.set_xticks(range(4))
    ax.set_xticklabels([NAMES[r] for r in roles])
    ax.set_yticks(range(4))
    ax.set_yticklabels([NAMES[r] for r in roles])
    ax.set_xlabel("Executor")
    ax.set_ylabel("Planner", labelpad=2)
    ax.tick_params(length=0, pad=2.5)
    ax.grid(False)
    for sp in ax.spines.values():
        sp.set_visible(False)
    for j in range(3):
        ax.plot([j + 0.5, j + 0.5], [-0.5, 3.5], color="white", lw=1.2)
    for i in range(3):
        ax.plot([-0.5, 3.5], [i + 0.5, i + 0.5], color="white", lw=1.2)
    ex_mean, pl_mean = M.mean(0), M.mean(1)
    for j, v in enumerate(ex_mean):
        ax.text(j, 4.05, f"{v:.1f}", ha="center", va="center", fontsize=7.8, color=INK, fontweight="bold")
    for i, v in enumerate(pl_mean):
        ax.text(4.02, i, f"{v:.1f}", ha="center", va="center", fontsize=7.8, color=INK, fontweight="bold")
    ax.text(4.02, 4.05, "mean", ha="center", va="center", fontsize=7.4, color=MID, style="italic")
    ax.set_xlim(-0.5, 4.45)
    ax.set_ylim(4.45, -0.5)
    cv.save("model_exchange")


# ---------------------------------------------------------------- Figure 4: repair
def fig_repair():
    rows = rows_csv(f"{DATA}/repair/overclaims.csv")
    tiers = [("T1_cosmetic", "Cosmetic"), ("T2_nearmiss", "Near miss"), ("T3_genuine", "Genuine")]
    modes = [("labeled", "type names visible", SKY), ("blinded", "type names masked", NAVY)]
    cv = Canvas(COL_W, 1.42)
    ax = cv.ax(0.44, 0.34, COL_W - 0.52, 0.96)
    x = np.arange(len(tiers))
    w = 0.34
    for m, (mode, lab, col) in enumerate(modes):
        vals, lo, hi = [], [], []
        for t, _ in tiers:
            r = [r for r in rows if r["tier"] == t and r["mode"] == mode][0]
            vals.append(float(r["overclaim"]) * 100)
            lo.append(float(r["ci_lo"]) * 100)
            hi.append(float(r["ci_hi"]) * 100)
        vals, lo, hi = map(np.array, (vals, lo, hi))
        xx = x + (m - 0.5) * w
        ax.bar(xx, vals, w * 0.9, color=col, label=lab, edgecolor="none")
        ax.errorbar(xx, vals, yerr=[vals - lo, hi - vals], fmt="none", ecolor=INK, elinewidth=0.7,
                    capsize=1.8, capthick=0.7)
        for xi, v, h in zip(xx, vals, hi):
            ax.text(xi, h + 3.0, f"{v:.0f}", ha="center", va="bottom", fontsize=7.6, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels([t[1] for t in tiers])
    ax.set_xlabel("Severity of the interface mismatch")
    ax.set_ylabel("Over-claimed (%)")
    ax.set_ylim(0, 114)
    ax.set_yticks([0, 50, 100])
    ax.set_xlim(-0.55, 2.55)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper left", handlelength=1.0, labelspacing=0.3, borderaxespad=0.05)
    cv.save("repair_overclaims")


# ---------------------------------------------------------------- Figure 6: ablations
def fig_ablation():
    """Plan content and executor context as tiles on one colour scale; aggregates from the logs."""
    cmap = LinearSegmentedColormap.from_list("c", ["#F6F9FC", "#CFE0F1", "#86B0DA", "#3A73AE"])
    vmin, vmax = 50, 97
    cv = Canvas(COL_W, 1.40)
    yb, gh = 0.30, 0.88                     # common bottom and height of both tile grids
    ty = yb + gh + 0.13

    def tile(ax, x, y, v, best):
        ax.add_patch(Rectangle((x - 0.5, y - 0.5), 1, 1, color=cmap((v - vmin) / (vmax - vmin)), lw=0))
        ax.text(x, y, f"{v:.1f}", ha="center", va="center", fontsize=8.0,
                color="white" if best else INK, fontweight="bold" if best else "normal")
        if best:
            ax.add_patch(Rectangle((x - 0.45, y - 0.45), 0.9, 0.9, fill=False, ec=CORAL, lw=1.3, zorder=4))

    def clean(ax):
        ax.grid(False)
        ax.tick_params(length=0, pad=2.5)
        for sp in ax.spines.values():
            sp.set_visible(False)

    # (a) plan content, one column of tiles
    plan = [("No planner", 88.1), ("Empty plan", 87.4), ("Real plan", 94.1)]
    ax = cv.ax(0.70, yb, 0.62, gh)
    cv.title(0.02, ty, "a", "The plan")
    for i, (lab, v) in enumerate(plan):
        tile(ax, 0, i, v, lab == "Real plan")
    for i in range(1, 3):
        ax.axhline(i - 0.5, color="white", lw=1.5)
    ax.set_xlim(-0.5, 0.5)
    ax.set_ylim(2.5, -0.5)
    ax.set_xticks([])
    ax.set_yticks(range(3))
    ax.set_yticklabels([p[0] for p in plan])
    clean(ax)

    # (b) executor context, 2x2 interaction grid
    vals = np.array([[59.3, 60.0], [56.3, 87.4]])  # rows: history off/on; cols: full context off/on
    ax = cv.ax(2.02, yb, 0.92, gh)
    cv.title(1.56, ty, "b", "The context")
    for i in range(2):
        for j in range(2):
            tile(ax, j, i, vals[i, j], (i, j) == (1, 1))
    ax.axvline(0.5, color="white", lw=1.5)
    ax.axhline(0.5, color="white", lw=1.5)
    ax.set_xlim(-0.5, 1.5)
    ax.set_ylim(1.5, -0.5)
    ax.set_xticks([0, 1])
    ax.set_xticklabels(["off", "on"])
    ax.set_yticks([0, 1])
    ax.set_yticklabels(["off", "on"])
    ax.set_xlabel("Full context", labelpad=2)
    ax.set_ylabel("History", labelpad=2)
    clean(ax)
    cv.save("ablations")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    fig_theory()
    fig_population()
    fig_model_exchange()
    fig_repair()
    fig_ablation()
