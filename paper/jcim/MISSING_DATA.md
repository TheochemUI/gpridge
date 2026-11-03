# Gaps in the figure rebuild

The figures come from the records in `records/`, most of them members of Zenodo deposit 10.5281/zenodo.23776354.
`records/PROVENANCE.tsv` gives the origin and the SHA-256 digest of every record file, and `records/SOURCE.txt` describes them.
The only calculations run for this rebuild are the xtb bond orders and the Pt(111) timing rerun.

## Manuscript figures that are not redrawn

The manuscript includes 30 figure files, and 24 of them are redrawn here.
These six are not, and the source paths below belong to the manuscript repository:

- `active_residual.pdf` is an illustration that `src/figures/active_residual.py` computes from formulas, with no record behind it.
- `gp_oie_loop.pdf` is a flowchart that Graphviz draws from `src/figures/gp_oie_loop.dot`.
- `length_scale_groups.pdf` comes from `src/figures/length_scale_groups.py`, which builds vinyl alcohol and acetaldehyde at standard bond lengths and needs featomic, xyzrender and a script from another repository.
- `reaction_density.pdf` needs GFN2-xTB density cubes for the four main-text reactions, and the deposit contains cubes for the hydrogen cyanide (HCN) and oxirane cases only.
- `reaction_hard_density.pdf` needs the same cubes for sulfolene and the Grignard addition, which the deposit lacks.
- `toc_graphic.pdf` is the graphical table-of-contents entry of the manuscript, a schematic drawn by `scripts/gen_toc_graphic.py`.

## Content left out of redrawn figures

`band-landscape.pdf` leaves out two parts of the manuscript figure.
The first is the Gaussian-process surface that the manuscript fits afresh in the plane of the band, with its variance contours.
The deposit keeps the images, the training rows and the saddle, but not that surface.
Fitting the surface again would make a model that no record contains.
The second is the strip of reactant, saddle and product structures, which the bonding figures already show.

`band-profile.pdf` joins the surrogate mean at the final images with straight lines.
The deposit stores the surrogate only at the images, so the redraw does not draw it between them.

## Records that are absent

The single-core search log of the matched Pt(111) starts is not in the deposit.
The climbing-image index in `pt_structures.pdf` is therefore the last `hi=` value in the campaign log of the same start.
