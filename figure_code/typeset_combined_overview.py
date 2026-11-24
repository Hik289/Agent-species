"""Typeset the overview's 35 label groups as real PDF/SVG text.

The image contains artwork only. Label positions and wording are editable in
combined_overview_labels.json. Fonts are subset-embedded in the PDF. The SVG
keeps text elements and embeds its artwork; it uses locally installed fonts.

Dependencies: reportlab, Pillow, pypdf. A 600 dpi PNG preview can be rendered
from the PDF with pdftoppm; PNG itself cannot retain vector text.
"""
from pathlib import Path
import base64
import hashlib
import html
import json
import re

from PIL import Image
from pypdf import PdfReader
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas


ROOT = Path(__file__).resolve().parents[1]
CODE = ROOT / "figure_code"
FIGURES = ROOT / "figures"
STEM = "combined_overview_vector_text"
SPEC = json.loads((CODE / "combined_overview_labels.json").read_text())
BACKGROUND = ROOT / SPEC["background"]

# Standard system locations, not project-specific machine paths. The selected
# face names are recorded, but font binaries are not distributed with the source.
FONT_DIRS = [
    Path("/System/Library/Fonts/Supplemental"),
    Path("/usr/share/fonts/truetype/msttcorefonts"),
    Path("/usr/share/fonts/truetype/liberation"),
    Path("/usr/share/fonts/truetype/liberation2"),
]
FONTS = {
    "rounded": {
        "files": ["Arial Rounded Bold.ttf", "arialbd.ttf", "LiberationSans-Bold.ttf"],
        "family": "Arial Rounded MT Bold, Arial Rounded MT, Arial, sans-serif",
        "style": "normal",
    },
    "bold": {
        "files": ["Arial Bold.ttf", "arialbd.ttf", "LiberationSans-Bold.ttf"],
        "family": "Arial, Liberation Sans, sans-serif",
        "style": "normal",
    },
    "narrow": {
        "files": ["Arial Narrow Bold.ttf", "arialnb.ttf", "LiberationSansNarrow-Bold.ttf"],
        "family": "Arial Narrow, Liberation Sans Narrow, sans-serif",
        "style": "normal",
    },
    "italic": {
        "files": ["Arial Bold Italic.ttf", "arialbi.ttf", "LiberationSans-BoldItalic.ttf"],
        "family": "Arial, Liberation Sans, sans-serif",
        "style": "italic",
    },
}


def register_fonts():
    for role, spec in FONTS.items():
        path = next((directory / name for name in spec["files"]
                     for directory in FONT_DIRS if (directory / name).is_file()), None)
        if path is None:
            raise FileNotFoundError(
                f"Install a matching {role} font or add its folder to FONT_DIRS.")
        name = "Overview_" + role
        pdfmetrics.registerFont(TTFont(name, str(path)))
        spec["pdf_name"] = name
        spec["selected_file"] = path.name


def prepare_labels():
    prepared = []
    for label in SPEC["labels"]:
        item = dict(label)
        font = FONTS[item["font"]]["pdf_name"]
        lines = item["text"].splitlines()
        widest = max(pdfmetrics.stringWidth(line, font, item["size"]) for line in lines)
        size = min(item["size"], item["size"] * item["max_width"] / widest)
        if size < SPEC["minimum_font_size_px"] - 0.01:
            raise ValueError(f"{item['id']} does not fit at the minimum print size")
        item["fitted_size"] = size
        item["lines"] = lines
        ascent, descent = pdfmetrics.getAscentDescent(font, size)
        offset = (ascent + descent) / 2
        item["baselines_from_top"] = [
            item["y"] + (i - (len(lines) - 1) / 2) * item["line_height"] + offset
            for i in range(len(lines))
        ]
        prepared.append(item)
    return prepared


def write_pdf(labels, width, height, scale):
    output = FIGURES / (STEM + ".pdf")
    pdf = canvas.Canvas(str(output), pagesize=(width * scale, height * scale),
                        pageCompression=1)
    pdf.setTitle("Agent Species overview with vector text")
    pdf.setAuthor("Anonymous")
    pdf.setCreator("ReportLab; editable label coordinates supplied separately")
    pdf.scale(scale, scale)
    pdf.drawImage(str(BACKGROUND), 0, 0, width=width, height=height)
    pdf.setFillColorRGB(0.04, 0.04, 0.04)
    for label in labels:
        pdf.setFont(FONTS[label["font"]]["pdf_name"], label["fitted_size"])
        for line, baseline in zip(label["lines"], label["baselines_from_top"]):
            draw = pdf.drawString if label["anchor"] == "start" else pdf.drawCentredString
            draw(label["x"], height - baseline, line)
    pdf.showPage()
    pdf.save()
    return output


def write_svg(labels, width, height, scale):
    data = base64.b64encode(BACKGROUND.read_bytes()).decode()
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width*scale:.6f}pt" '
        f'height="{height*scale:.6f}pt" viewBox="0 0 {width} {height}">',
        '<title>Evolution, interface rules, and compatibility measurement</title>',
        '<desc>Raster artwork with 35 editable vector text groups.</desc>',
        f'<image id="artwork" width="{width}" height="{height}" href="data:image/png;base64,{data}"/>',
        '<g id="editable-labels" fill="#0a0a0a" font-weight="700">',
    ]
    for label in labels:
        font = FONTS[label["font"]]
        parts.append(
            f'<text id="{label["id"]}" x="{label["x"]}" '
            f'text-anchor="{label["anchor"]}" font-family="{html.escape(font["family"])}" '
            f'font-style="{font["style"]}" font-size="{label["fitted_size"]:.6f}">')
        for line, baseline in zip(label["lines"], label["baselines_from_top"]):
            parts.append(f'<tspan x="{label["x"]}" y="{baseline:.6f}">{html.escape(line)}</tspan>')
        parts.append('</text>')
    parts.extend(['</g>', '</svg>'])
    output = FIGURES / (STEM + ".svg")
    output.write_text("\n".join(parts) + "\n")
    return output


def validate(pdf_path, svg_path, labels, scale):
    reader = PdfReader(pdf_path)
    assert len(reader.pages) == 1
    normalized = lambda text: re.sub(r"\s+", " ", text).strip()
    text = normalized(reader.pages[0].extract_text())
    for label in labels:
        assert normalized(label["text"]) in text, label["id"]
    assert svg_path.read_text().count('<text id=') == 35
    fonts = []
    for reference in reader.pages[0]["/Resources"]["/Font"].values():
        font = reference.get_object()
        if font.get("/Subtype") == "/TrueType":
            descriptor = font["/FontDescriptor"].get_object()
            assert "/FontFile2" in descriptor
            fonts.append(str(font["/BaseFont"]))
    report = {
        "label_groups": len(labels),
        "pdf_text_search_verified": True,
        "svg_editable_text_elements": 35,
        "minimum_label_size_pt": min(label["fitted_size"] * scale for label in labels),
        "embedded_truetype_subsets": fonts,
        "artwork_sha256": hashlib.sha256(BACKGROUND.read_bytes()).hexdigest(),
        "artwork": "Raster image without human-readable labels; icon symbols remain artwork.",
        "vector_content": "All 35 human-readable label groups are real text, not outlines or OCR-only text.",
        "font_files_used": {role: spec["selected_file"] for role, spec in FONTS.items()},
    }
    (CODE / "vector_text_validation.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    width, height = Image.open(BACKGROUND).size
    assert (width, height) == (SPEC["canvas"]["width"], SPEC["canvas"]["height"])
    scale = SPEC["canvas"]["pdf_width_pt"] / width
    register_fonts()
    labels = prepare_labels()
    pdf_path = write_pdf(labels, width, height, scale)
    svg_path = write_svg(labels, width, height, scale)
    validate(pdf_path, svg_path, labels, scale)
