# Figure sources

The main overview combines population evolution, module exchange, offspring testing, and compatibility analysis.

- [PNG preview](../figures/combined_overview_vector_text.png) for the repository page.
- [PDF](../figures/combined_overview_vector_text.pdf) with selectable, searchable labels and embedded font subsets.
- [SVG](../figures/combined_overview_vector_text.svg) with editable text and the artwork included inline.
- [Artwork layer](../figures/combined_overview_artwork.png) without labels.

The labels are vector text. The underlying illustration remains a raster image. The PNG is a raster preview of the completed figure.

## Edit the overview labels

Change the wording, positions, sizes, and font roles in [combined_overview_labels.json](combined_overview_labels.json). Then run from the repository root:

```bash
python -m pip install reportlab Pillow pypdf
python figure_code/typeset_combined_overview.py
```

The script writes the PDF and SVG and checks that every label is searchable in the PDF. It uses the Arial font families listed in the script; update its font search locations if needed. The supplied PDF embeds its fonts and can be viewed without installing them. Editing or viewing the SVG with the same appearance requires matching local fonts.

To refresh the README's PNG preview with Poppler:

```bash
pdftoppm -r 600 -singlefile -png figures/combined_overview_vector_text.pdf figures/combined_overview_vector_text
```

## Other figures

The plotting commands in the [main README](../README.md#reproduce) use the released model-assignment and search data. These scripts redraw saved measurements; they do not run model experiments.
