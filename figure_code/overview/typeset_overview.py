#!/usr/bin/env python3
"""Typeset the labels of the overview figure as selectable vector text.

The artwork (artwork.png, 1838 x 856 px) carries no text. Every label below has an
anchor and a slot (free width) in pixels of the artwork. A first XeLaTeX pass
measures each label at 10 pt; each role then gets the largest size at which all of
its labels fit their slots, capped by a design size, so sizes are uniform within a
role. The second pass writes figures/overview.pdf and the PNG preview.

Fonts: Kalam (text; SIL Open Font License, https://fonts.google.com/specimen/Kalam)
and STIX Two Math (formulas; shipped with TeX Live). Set KALAM_DIR or STIX_DIR if the
fonts live elsewhere.

    python figure_code/overview/typeset_overview.py
"""
import glob
import os
import re
import shutil
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.normpath(os.path.join(HERE, "../.."))
PRINT_W = 455.24                       # pt, the paper's text width
IMG_W, IMG_H = 1838, 856
S = PRINT_W / IMG_W                    # pt per pixel


def font_dir(env, pattern, hints):
    if os.environ.get(env):
        return os.environ[env].rstrip("/") + "/"
    for h in hints:
        hit = glob.glob(os.path.join(os.path.expanduser(h), pattern))
        if hit:
            return os.path.dirname(hit[0]) + "/"
    sys.exit(f"Cannot find {pattern}; set {env} to the folder that contains it.")


KD = font_dir("KALAM_DIR", "Kalam-Regular.ttf",
              ["~/Library/Fonts", "/Library/Fonts", "/usr/share/fonts/truetype/kalam",
               "/usr/share/fonts/truetype/google-fonts",
               "/Applications/Mathematica.app/Contents/SystemFiles/Fonts/TrueType"])
FD = font_dir("STIX_DIR", "STIXTwoMath-Regular.otf",
              ["/usr/local/texlive/*/texmf-dist/fonts/opentype/public/stix2-otf",
               "/usr/share/texlive/texmf-dist/fonts/opentype/public/stix2-otf",
               "~/Library/Fonts", "/Library/Fonts"])

# role: (font switch, design size cap in pt, leading factor)
ROLE = {
    "head":   (r"\kalamB", 13.0, 1.10),
    "band":   (r"\kalamB", 10.6, 1.02),
    "lab":    (r"\kalamB", 8.0, 1.10),
    "card":   (r"\kalamB", 8.4, 1.10),
    "pill":   (r"\kalamB", 7.8, 1.10),
    "code":   (r"\kalamB", 7.2, 1.10),
    "check":  (r"\kalamR", 7.8, 1.10),
    "res1":   (r"\kalamB", 7.9, 1.10),
    "res2":   (r"\kalamR", 7.9, 1.10),
    "chip":   (r"\kalamB", 7.2, 1.22),
    "rii":    (r"", 6.9, 1.10),
    "legend": (r"\kalamR", 7.6, 1.10),
}

# (role, latex, anchor, x px, y px, slot px)
L = [
    ("head", "Evolve agents", "center", 247, 53, 330),
    ("head", "Cross two lineages", "center", 708, 52, 370),
    ("head", "Offspring assay", "center", 1172, 55, 350),
    ("head", "What we find", "center", 1620, 50, 330),

    ("lab", "population", "center", 299, 134, 132),
    ("lab", "planning", "center", 68, 219, 106),
    ("lab", "memory", "center", 69, 337, 106),
    ("lab", "QA", "center", 64, 452, 96),
    ("lab", r"genome $g$", "west", 368, 527, 118),
    ("lab", r"interface $e$", "west", 368, 597, 122),
    ("lab", r"parent $a$", "center", 548, 317, 118),
    ("lab", r"parent $b$", "center", 688, 318, 118),
    ("lab", r"hybrid", "center", 838, 318, 118),
    ("lab", "free-text plan", "center", 595, 501, 168),
    ("lab", "score", "center", 1339, 210, 80),
    ("lab", r"compatibility $K$", "center", 1068, 248, 186),
    ("lab", "lineages", "center", 1287, 259, 120),

    ("card", "soft interface", "center", 596, 378, 175),
    ("card", "strict interface", "center", 814, 378, 180),
    ("card", "species?", "center", 1170, 534, 200),

    ("pill", "select", "center", 141, 520, 92),
    ("pill", "mutate", "center", 62, 630, 84),
    ("pill", "recombine", "center", 194, 630, 108),
    ("pill", "hybrid works", "center", 596, 640, 136),
    ("pill", "hybrid fails", "center", 820, 640, 132),
    ("code", r"Plan\{steps\}", "center", 794, 452, 122),

    ("check", "compatible within", "west", 1080, 570, 220),
    ("check", "isolated between", "west", 1080, 601, 220),
    ("check", "persistent", "west", 1080, 633, 220),
    ("check", "divergent", "west", 1080, 664, 220),

    ("res1", "spontaneous evolution", "west", 1578, 153, 240),
    ("res2", "one species", "west", 1578, 193, 236),
    ("res1", "fixed strict interfaces", "west", 1578, 292, 240),
    ("res2", "lasting barrier", "west", 1578, 334, 236),
    ("res1", "evolving interfaces", "west", 1582, 438, 222),
    ("res2", "barrier fades", "west", 1582, 474, 222),
    ("res1", "plan once, act cheap", "west", 1582, 585, 238),
    ("res2", r"better, 5$\times$ cheaper", "west", 1582, 622, 238),

    ("band", r"Epistatic\\Speciation Theory", "west", 36, 778, 290),
    ("chip", r"hybrid load\\{\normalfont$K(a,b)=\bar f-\Lambda$}", "center", 553, 777, 220),
    ("chip", r"soft vs.\ strict interfaces\\{\normalfont$\symup{RII}\le\varepsilon\,|\partial Q|/\tilde f$\enspace vs.\enspace$\symup{RII}=1$}", "center", 978, 777, 350),
    ("chip", r"smooth landscapes\\{\normalfont$f$ concave\enspace$\Rightarrow$\enspace$\symup{RII}\le0$}", "center", 1450, 777, 268),

    ("rii", r"$\symup{RII}=1-\dfrac{K_{AB}}{\sqrt{K_{AA}\,K_{BB}}}$", "center", 1172, 462, 290),

    ("legend", "evolution", "west", 1712, 741, 98),
    ("legend", "crossover", "west", 1712, 775, 98),
    ("legend", "assay", "west", 1712, 808, 98),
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


# ---- pass 1: measure every line of every label at 10 pt
meas = [r"\documentclass{article}"] + PRE + [r"\begin{document}", r"\newlength\w"]
for k, (role, t, *_r) in enumerate(L):
    font = ROLE[role][0]
    for j, ln in enumerate(t.split(r"\\")):
        meas.append(r"\settowidth\w{%s\fontsize{10}{12}\selectfont %s}\typeout{W %d %d \the\w}" % (font, ln, k, j))
meas += [r"\end{document}"]
open(os.path.join(HERE, "_measure.tex"), "w").write("\n".join(meas) + "\n")
xelatex("_measure.tex")
width10 = {}
for m in re.finditer(r"W (\d+) (\d+) ([\d.]+)pt", open(os.path.join(HERE, "_measure.log")).read()):
    k = int(m.group(1))
    width10[k] = max(width10.get(k, 0.0), float(m.group(3)))

size = {}
for role, (_, cap, _l) in ROLE.items():
    fits = [10 * slot * S / width10[k] for k, (r, t, a, x, y, slot) in enumerate(L) if r == role]
    if fits:
        size[role] = min(cap, min(fits))
size["res1"] = size["res2"] = min(size["res1"], size["res2"])

# ---- pass 2: the figure
tex = [r"\documentclass[tikz,border=0pt]{standalone}"] + PRE + [
    r"\definecolor{ink}{HTML}{1B2232}",
    r"\begin{document}",
    r"\begin{tikzpicture}[x=1pt,y=-1pt]",
    r"\node[anchor=north west,inner sep=0] at (0,0) {\includegraphics[width=%.3fpt]{artwork.png}};" % PRINT_W,
    r"\useasboundingbox (0,0) rectangle (%.3f,%.3f);" % (PRINT_W, IMG_H * S)]
for role, t, anchor, x, y, slot in L:
    font, _, lf = ROLE[role]
    sz = size[role]
    align = "left" if anchor == "west" else "center"
    tex.append(r"\node[anchor=%s,inner sep=0,text=ink,font=%s\fontsize{%.2f}{%.2f}\selectfont,align=%s] at (%.2f,%.2f) {%s};"
               % (anchor, font, sz, sz * lf, align, x * S, y * S, t))
tex += [r"\end{tikzpicture}", r"\end{document}"]
open(os.path.join(HERE, "overview.tex"), "w").write("\n".join(tex) + "\n")
xelatex("overview.tex")
shutil.copy(os.path.join(HERE, "overview.pdf"), os.path.join(ROOT, "figures", "overview.pdf"))
try:
    import fitz  # PyMuPDF
    fitz.open(os.path.join(ROOT, "figures", "overview.pdf"))[0].get_pixmap(dpi=300).save(
        os.path.join(ROOT, "figures", "overview.png"))
except ImportError:
    subprocess.run(["pdftoppm", "-r", "300", "-singlefile", "-png",
                    os.path.join(ROOT, "figures", "overview.pdf"), os.path.join(ROOT, "figures", "overview")], check=True)
for ext in ("aux", "log", "pdf", "tex"):
    for stem in ("_measure", "overview"):
        p = os.path.join(HERE, f"{stem}.{ext}")
        if os.path.exists(p):
            os.remove(p)
print({r: round(v, 2) for r, v in size.items()})
print("wrote figures/overview.pdf and figures/overview.png")
