#!/usr/bin/env python3
"""Erase the raster lettering of the generated overview illustration.

Input:  artwork_raw.png (the generated illustration, 1862 x 845 px) and ocr.json (text
        boxes found by Apple Vision OCR on it).
Output: artwork.png, the same illustration without lettering, ready for
        typeset_overview.py to set every label as selectable vector text.

Steps
1. Inside each padded text box, dark connected components lying fully inside the box are
   glyphs; components that leave the box (outlines, arrows, icons) are kept. Glyphs, grown
   by a few pixels, are refilled by normalized convolution from clean pixels of the same
   outlined region.
2. Faint ghosts of the lettering are smoothed away: pixels close to an area's background
   colour are replaced by a wide normalized-convolution blur of those same pixels; areas on
   the white page are set to the page colour. Two separator dots of the theory band that
   sat inside text boxes are restored.
3. A messy edge junction in the "one species" graph is redrawn as two clean edges.
4. The title banner is resized to fit its new title: its rounded ends keep their shape,
   the middle is rescaled with a smooth ramp, and the page colour is restored outside the
   banner outline.

    python clean_artwork.py
"""
import json
import os

import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi

HERE = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(HERE, "artwork_raw.png")
OUT = os.path.join(HERE, "artwork.png")

orig = np.asarray(Image.open(RAW).convert("RGB")).astype(np.float32)
im = orig.copy()
H, W, _ = im.shape
ocr = json.load(open(os.path.join(HERE, "ocr.json")))["lines"]


def lum(a):
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


# ---------------------------------------------------------------- 1. erase the glyphs
SKIP = {"→", "0→", "ni •", "КAВ", "RII = 1 - KAA KBB"}     # arrows and icons read as text
GROW = 4
BOXES = [ln["box"] for ln in ocr if ln["text"].strip() not in SKIP]
# the OCR box of "- interface e" starts on the pointer arrow; start after it
BOXES = [[201, 650, 303, 676] if abs(b[0] - 189) < 2 and abs(b[1] - 650) < 2 else b for b in BOXES]
EXTRA = [
    (1348, 338, 1374, 364),    # K under the heat map (missed by the OCR)
    (1188, 396, 1482, 488),    # RII formula with its fraction bar and radical
]


def erase_box(box, pad=6, margin=40, dark_thr=150):
    global im
    x0, y0, x1, y1 = [int(round(v)) for v in box]
    bx0, by0 = max(0, x0 - pad), max(0, y0 - pad)
    bx1, by1 = min(W, x1 + pad), min(H, y1 + pad)
    X0, Y0 = max(0, bx0 - margin), max(0, by0 - margin)
    X1, Y1 = min(W, bx1 + margin), min(H, by1 + margin)
    sub = im[Y0:Y1, X0:X1].copy()
    L = lum(sub)
    dark = L < dark_thr
    inbox = np.zeros_like(dark)
    inbox[by0 - Y0:by1 - Y0, bx0 - X0:bx1 - X0] = True
    lab, _ = ndi.label(dark, structure=np.ones((3, 3)))
    glyph = np.zeros_like(dark)
    outline = np.zeros_like(dark)
    for k, sl in enumerate(ndi.find_objects(lab), start=1):
        ys, xs = sl
        comp = lab[sl] == k
        inside = (ys.start >= by0 - Y0 and ys.stop <= by1 - Y0 and
                  xs.start >= bx0 - X0 and xs.stop <= bx1 - X0)
        (glyph if inside else outline)[sl] |= comp
    if not glyph.any():
        return 0
    keep = ndi.binary_dilation(outline, iterations=2)
    mask = ndi.binary_dilation(glyph, iterations=GROW) & inbox & ~keep
    near = ndi.binary_dilation(glyph, iterations=GROW + 3)
    region_lab, _ = ndi.label(~keep, structure=np.ones((3, 3)))
    out = sub.copy()
    for r in np.unique(region_lab[mask]):
        if r == 0:
            continue
        need = mask & (region_lab == r)
        valid = ((region_lab == r) & ~near & ~dark & (L > 175)).astype(np.float32)
        filled = np.zeros_like(need)
        for sigma in (2, 3, 5, 8, 12, 18, 27, 40, 60):
            wsum = ndi.gaussian_filter(valid, sigma)
            ok = need & ~filled & (wsum > 0.02)
            if ok.any():
                for c in range(3):
                    num = ndi.gaussian_filter(sub[..., c] * valid, sigma)
                    out[..., c][ok] = num[ok] / wsum[ok]
                filled |= ok
            if not (need & ~filled).any():
                break
        rest = need & ~filled
        if rest.any():
            out[rest] = np.median(sub[valid.astype(bool)], axis=0) if valid.any() else 255
    im[Y0:Y1, X0:X1] = out
    return int(mask.sum())


for b in BOXES:
    if b[1] > 770:                     # theory band: keep clear of its outline (y ~ 772-775 and ~829)
        erase_box((b[0], max(b[1], 779), b[2], min(b[3], 823)), pad=2)
    else:
        erase_box(b)
for b in EXTRA:
    erase_box(b, pad=3)
im = np.clip(im, 0, 255).astype(np.uint8).astype(np.float32)   # same rounding as a saved PNG

# ---------------------------------------------------------------- 2. smooth the ghosts
boxes = [ln["box"] for ln in ocr if ln["text"].strip() not in {"→", "0→", "ni •"}]
boxes += [(1348, 338, 1374, 364), (1188, 396, 1482, 488)]
PAD = 10
for b in boxes:
    x0, y0, x1, y1 = [int(round(v)) for v in b]
    if y0 > 770:                       # theory band: stay inside the pills
        x0, y0, x1, y1 = x0 - 4, max(y0, 779) - 2, x1 + 4, min(y1, 823) + 2
    else:
        x0, y0, x1, y1 = x0 - PAD, y0 - PAD, x1 + PAD, y1 + PAD
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(W, x1), min(H, y1)
    sub = im[y0:y1, x0:x1]
    med = np.median(sub.reshape(-1, 3), axis=0)
    bg = (np.abs(sub - med).sum(2) < 60) & (lum(sub) > 170)
    if med.min() > 246:                # white page
        sub[bg] = med
    else:
        w = bg.astype(np.float32)
        ws = ndi.gaussian_filter(w, 8)
        for c in range(3):
            num = ndi.gaussian_filter(sub[..., c] * w, 8)
            blur = np.where(ws > 1e-3, num / np.maximum(ws, 1e-3), sub[..., c])
            sub[..., c] = np.where(bg, blur, sub[..., c])
    im[y0:y1, x0:x1] = sub

band = (slice(790, 815), slice(0, W))  # separator dots of the theory band
dark_o = lum(orig[band]) < 110
dark_c = lum(im[band]) < 110
lab, _ = ndi.label(dark_o)
for k, sl in enumerate(ndi.find_objects(lab), start=1):
    hgt, wid = sl[0].stop - sl[0].start, sl[1].stop - sl[1].start
    cx = (sl[1].start + sl[1].stop) // 2
    if hgt <= 9 and wid <= 9 and not dark_c[sl].any() and min(abs(cx - 663), abs(cx - 1540)) <= 8:
        ys = slice(790 + sl[0].start - 3, 790 + sl[0].stop + 3)
        xs = slice(sl[1].start - 3, sl[1].stop + 3)
        im[ys, xs] = orig[ys, xs]
im = np.clip(im, 0, 255).astype(np.uint8).astype(np.float32)

# ---------------------------------------------------------------- 3. redraw one graph junction
P1, P2, P3 = (1685.1, 230.8), (1728.4, 238.6), (1696.6, 266.4)     # node centres
NODES = [P1, P2, P3]
R_KEEP = 10.6                                                      # node disc incl. outline
INK = (11, 14, 30)
X0, Y0, X1, Y1 = 1686, 228, 1720, 262
yy, xx = np.mgrid[Y0:Y1, X0:X1]
far = np.ones(xx.shape, bool)
for (cx, cy) in NODES:
    far &= (xx - cx) ** 2 + (yy - cy) ** 2 > R_KEEP ** 2
card = np.median(im[290:300, 1640:1700].reshape(-1, 3), axis=0)
patch = im[Y0:Y1, X0:X1]
patch[far] = card
im[Y0:Y1, X0:X1] = patch
SS = 6
w, h = (X1 - X0 + 20) * SS, (Y1 - Y0 + 20) * SS
ox, oy = X0 - 10, Y0 - 10
layer = Image.new("L", (w, h), 0)
d = ImageDraw.Draw(layer)
for p, q in ((P1, P2), (P1, P3)):
    v = np.array([q[0] - p[0], q[1] - p[1]])
    v /= np.linalg.norm(v)
    s = np.array(p) + v * (R_KEEP - 1.5)
    e = np.array(q) - v * (R_KEEP - 1.5)
    d.line([((s[0] - ox) * SS, (s[1] - oy) * SS), ((e[0] - ox) * SS, (e[1] - oy) * SS)],
           fill=255, width=int(3.4 * SS))
alpha = np.asarray(layer.resize((w // SS, h // SS), Image.Resampling.LANCZOS)).astype(np.float32) / 255
yy, xx = np.mgrid[oy:oy + h // SS, ox:ox + w // SS]
for (cx, cy) in NODES:
    alpha[(xx - cx) ** 2 + (yy - cy) ** 2 <= (R_KEEP - 2.2) ** 2] = 0
reg = im[oy:oy + h // SS, ox:ox + w // SS]
for c in range(3):
    reg[..., c] = reg[..., c] * (1 - alpha) + INK[c] * alpha
im[oy:oy + h // SS, ox:ox + w // SS] = reg
im = np.clip(im, 0, 255).astype(np.uint8).astype(np.float32)

# ---------------------------------------------------------------- 4. resize the title banner
BL, BR, BY = 565, 1297, 90         # banner columns (with its halo) and its last row
EXTRA, CAP, RAMP = -277, 60, 90    # change in width; unscaled ends; ramp to the full scale
ban = im[0:BY, BL:BR]
Wo = ban.shape[1]
Wn = Wo + EXTRA
u = np.arange(Wn) + 0.5


def stretch_profile(smid):
    s = np.ones(Wn)
    for i, x in enumerate(u):
        d = min(x, Wn - x)                                  # distance to the nearer end
        if d > CAP:
            t = min(1.0, (d - CAP) / RAMP)
            s[i] = 1 + (smid - 1) * (0.5 - 0.5 * np.cos(np.pi * t))
    return s


lo, hi = 0.05, 4.0                                          # middle scale that adds EXTRA
for _ in range(60):
    smid = (lo + hi) / 2
    if (1 / stretch_profile(smid)).sum() < Wo:
        hi = smid
    else:
        lo = smid
s = stretch_profile((lo + hi) / 2)
f = np.cumsum(1 / s) - 0.5 / s                              # source column of each new column
f = f * (Wo - 1) / f[-1]
xi = np.floor(f).astype(int).clip(0, Wo - 2)
wt = (f - xi)[None, :, None]
wide = ban[:, xi] * (1 - wt) + ban[:, xi + 1] * wt
side = np.concatenate([im[0:BY, 300:BL - 5], im[0:BY, BR + 5:1560]], axis=1)
page = np.median(side, axis=1)                              # page colour of each row
dark = lum(wide) < 140
inside = np.zeros(dark.shape, bool)
for x in range(Wn):
    ys = np.where(dark[:, x])[0]
    if len(ys):
        inside[ys.min():ys.max() + 1, x] = True
keep = ndi.binary_dilation(ndi.binary_fill_holes(inside), iterations=2)
wide = np.where(keep[..., None], wide, page[:, None, :])
NL = int(round((BL + BR) / 2 - Wn / 2))
im[0:BY, min(NL, BL) - 8:max(NL + Wn, BR) + 8] = page[:, None, :]
im[0:BY, NL:NL + Wn] = wide

Image.fromarray(np.clip(im, 0, 255).astype(np.uint8)).save(OUT)
print("wrote", OUT)
