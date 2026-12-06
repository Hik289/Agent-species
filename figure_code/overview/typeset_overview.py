#!/usr/bin/env python3
"""Typeset the labels of the overview figure (Figure 1) as selectable vector text.

The artwork (artwork.png, 1862 x 845 px, written by clean_artwork.py) carries no text.
Every label below has an anchor and a slot (free width) in pixels of the artwork. A first
XeLaTeX pass measures each label at 10 pt; each role then gets the largest size at which
all of its labels fit their slots, capped by a design size taken from the lettering of the
original illustration, so sizes are uniform within a role. The second pass writes the
figure as a PDF (and, if OUT_PNG is set, a 300 dpi PNG preview).

Fonts: Kalam (text; SIL Open Font License, https://fonts.google.com/specimen/Kalam) and
STIX Two Math (formulas; shipped with TeX Live). Set KALAM_DIR or STIX_DIR if the fonts
live elsewhere. Needs XeLaTeX.

    python typeset_overview.py
"""
import glob
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../.."))
OUT_PDF = os.path.join(ROOT, "figures", "overview.pdf")
OUT_PNG = os.path.join(ROOT, "figures", "overview.png")     # None: no preview
PRINT_W = 455.24                                            # pt, print width of the figure
IMG_W, IMG_H = 1862, 845
S = PRINT_W / IMG_W                                         # pt per pixel


def font_dir(env, pattern, hints):
    if os.environ.get(env):
        return os.environ[env].rstrip("/") + "/"
    for h in hints:
        hit = glob.glob(os.path.join(os.path.expanduser(h), pattern))
        if hit:
            return os.path.dirname(sorted(hit)[-1]) + "/"
    sys.exit(f"Cannot find {pattern}; set {env} to the folder that contains it.")


KD = font_dir("KALAM_DIR", "Kalam-Regular.ttf",
              ["~/Library/Fonts", "/Library/Fonts", "/usr/share/fonts/truetype/kalam",
               "/usr/share/fonts/truetype/google-fonts", "~/.fonts", "~/.local/share/fonts",
               "/Applications/Mathematica.app/Contents/SystemFiles/Fonts/TrueType"])
FD = font_dir("STIX_DIR", "STIXTwoMath-Regular.otf",
              ["/usr/local/texlive/*/texmf-dist/fonts/opentype/public/stix2-otf",
               "/usr/share/texlive/texmf-dist/fonts/opentype/public/stix2-otf",
               "/usr/share/texmf/fonts/opentype/public/stix2-otf",
               "~/Library/Fonts", "/Library/Fonts"])

# role: (font switch, colour, design size cap in pt)
ROLE = {
    "title":  (r"\kalamB", "ink", 12.6),
    "orange": (r"\kalamB", "orng", 8.6),
    "head":   (r"\kalamB", "ink", 9.0),
    "sub":    (r"\kalamB", "ink", 8.4),
    "lab":    (r"\kalamB", "ink", 6.3),
    "call":   (r"\kalamB", "ink", 6.0),
    "pill":   (r"\kalamB", "ink", 7.8),
    "code":   (r"\kalamB", "ink", 7.0),
    "band":   (r"\kalamB", "ink", 9.0),
    "chip":   (r"\kalamB", "ink", 8.2),
    "rii":    (r"",        "ink", 8.4),
}

# (role, latex, anchor, x px, y px, slot px)
L = [
    ("title", "On the Origin of Agent Species", "center", 930, 41, 640),
    ("orange", "every checkpoint", "center", 1017, 107, 250),

    ("head", "Niches", "center", 158, 124, 170),
    ("head", "Shared LLM", "center", 115, 312, 190),
    ("head", r"Agent genome $g$", "center", 157, 498, 250),
    ("head", "Evolve", "center", 519, 172, 300),
    ("head", r"Cross lineages\enspace$a\otimes b$", "center", 889, 177, 310),
    ("head", "Offspring assay", "center", 1326, 175, 400),
    ("head", "Species?", "center", 1727, 176, 220),

    ("sub", "Soft interface", "center", 544, 569, 300),
    ("sub", "Strict interface", "center", 903, 569, 300),
    ("sub", "Evolving interface", "center", 1253, 573, 300),
    ("sub", "Plan once, act cheap", "center", 1612, 570, 320),

    ("lab", "planning", "center", 62, 244, 108),
    ("lab", "memory", "center", 166, 244, 96),
    ("lab", "QA", "center", 251, 242, 64),
    ("lab", "select", "center", 395, 474, 86),
    ("lab", "mutate", "center", 491, 474, 88),
    ("lab", "recombine", "center", 615, 474, 124),
    ("lab", r"parent $a$", "center", 801, 316, 116),
    ("lab", r"parent $b$", "center", 802, 459, 116),
    ("lab", "hybrid", "center", 981, 406, 104),
    ("lab", "score", "center", 1246, 328, 86),
    ("lab", r"$K$", "center", 1361, 351, 44),
    ("lab", "lineages", "center", 1502, 358, 104),
    ("lab", "one species", "center", 1720, 316, 170),
    ("lab", "barrier", "center", 1721, 456, 124),
    ("call", "module", "west", 205, 591, 90),
    ("call", r"interface $e$", "west", 204, 663, 106),

    ("pill", "hybrid works", "center", 543, 713, 210),
    ("pill", "hybrid fails", "center", 903, 712, 210),
    ("pill", "barrier fades", "center", 1254, 710, 210),
    ("pill", r"5$\times$ cheaper", "center", 1614, 712, 210),
    ("code", r"Plan\{steps\}", "center", 834, 639, 136),

    ("band", "Epistatic Speciation Theory", "center", 231, 803, 400),
    ("chip", r"$K=\bar f-\Lambda$", "center", 556, 803, 160),
    ("chip", r"$\symup{RII}$ grows with $L^2$", "center", 810, 803, 245),
    ("chip", r"soft: $\symup{RII}\le\varepsilon\,|\partial Q|/\tilde f$", "center", 1121, 803, 272),
    ("chip", r"strict: $\symup{RII}=1$", "center", 1411, 803, 205),
    ("chip", r"concave $f\Rightarrow\symup{RII}\le0$", "center", 1701, 803, 262),

    ("rii", r"$\symup{RII}=1-\dfrac{K_{AB}}{\sqrt{K_{AA}\,K_{BB}}}$", "center", 1332, 440, 268),
]

PRE = [r"\usepackage{amsmath}",
       r"\usepackage{fontspec}",
       r"\usepackage{unicode-math}",
       r"\setmainfont{Kalam}[Path=%s, Extension=.ttf, UprightFont=*-Regular, BoldFont=*-Bold]" % KD,
       r"\setmathfont{STIXTwoMath-Regular.otf}[Path=%s]" % FD,
       r"\newcommand{\kalamB}{\bfseries}",
       r"\newcommand{\kalamR}{\mdseries}"]


def xelatex(name):
    subprocess.run(["xelatex", "-interaction=nonstopmode", "-halt-on-error", name],
                   cwd=HERE, stdout=subprocess.DEVNULL, check=True)


# ---- pass 1: measure every label at 10 pt
meas = [r"\documentclass{article}"] + PRE + [r"\begin{document}", r"\newlength\w"]
for k, (role, t, *_r) in enumerate(L):
    meas.append(r"\settowidth\w{%s\fontsize{10}{12}\selectfont %s}\typeout{W %d \the\w}" % (ROLE[role][0], t, k))
meas += [r"\end{document}"]
open(os.path.join(HERE, "_measure.tex"), "w").write("\n".join(meas) + "\n")
xelatex("_measure.tex")
width10 = {int(m.group(1)): float(m.group(2))
           for m in re.finditer(r"W (\d+) ([\d.]+)pt", open(os.path.join(HERE, "_measure.log")).read())}
size = {}
for role, (_, _c, cap) in ROLE.items():
    fits = [10 * slot * S / width10[k] for k, (r, t, a, x, y, slot) in enumerate(L) if r == role]
    if fits:
        size[role] = min(cap, min(fits))

# ---- pass 2: the figure
tex = [r"\documentclass[tikz,border=0pt]{standalone}"] + PRE + [
    r"\definecolor{ink}{HTML}{10162B}",
    r"\definecolor{orng}{HTML}{EE5A16}",
    r"\begin{document}",
    r"\begin{tikzpicture}[x=1pt,y=-1pt]",
    r"\node[anchor=north west,inner sep=0] at (0,0) {\includegraphics[width=%.3fpt]{artwork.png}};" % PRINT_W,
    r"\useasboundingbox (0,0) rectangle (%.3f,%.3f);" % (PRINT_W, IMG_H * S)]
for role, t, anchor, x, y, slot in L:
    font, col, _ = ROLE[role]
    sz = size[role]
    tex.append(r"\node[anchor=%s,inner sep=0,text=%s,font=%s\fontsize{%.2f}{%.2f}\selectfont] at (%.2f,%.2f) {%s};"
               % (anchor, col, font, sz, sz * 1.1, x * S, y * S, t))
tex += [r"\end{tikzpicture}", r"\end{document}"]
open(os.path.join(HERE, "overview.tex"), "w").write("\n".join(tex) + "\n")
xelatex("overview.tex")
os.makedirs(os.path.dirname(OUT_PDF), exist_ok=True)
shutil.copy(os.path.join(HERE, "overview.pdf"), OUT_PDF)
if OUT_PNG:
    try:
        import fitz  # PyMuPDF
        fitz.open(OUT_PDF)[0].get_pixmap(dpi=300).save(OUT_PNG)
    except ImportError:
        subprocess.run(["pdftoppm", "-r", "300", "-singlefile", "-png", OUT_PDF, OUT_PNG[:-4]], check=True)
for stem in ("_measure", "overview"):
    for ext in ("aux", "log", "pdf", "tex"):
        p = os.path.join(HERE, f"{stem}.{ext}")
        if os.path.exists(p):
            os.remove(p)
print("wrote", OUT_PDF, "and", OUT_PNG if OUT_PNG else "no preview")
