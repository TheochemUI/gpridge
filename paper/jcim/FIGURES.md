# Figures

These PDFs are the figures of the GPRidge manuscript for the Journal of Chemical Information and Modeling, redrawn from the records in `records/`.
Each file name is the name in the manuscript's `includegraphics` command.

## Build

Run these commands from the repository root:

```sh
pixi run -e jcim jcim-figures
pixi run -e jcim jcim-figures-test
```

The first command runs `build.sh`, which draws the figures with `remake_figures.py` and typesets `figures.tex` into `figures.pdf`.
The second command rebuilds the figures and then runs `test_figures.py`.
The `jcim` environment of `pixi.toml` declares every requirement: Python 3.12, ASE, h5py, Matplotlib, NumPy, pypdf, Tectonic and chemparseplot 1.13.2.
Tectonic downloads its TeX bundle on first use, so the first build needs a network connection.
The Atkinson Hyperlegible fonts are in `fonts/`, with their licence in `fonts/OFL.txt`.

## Outputs

- The 24 PDFs are in `figures/`, and `generated/manifest.json` lists them.
- `generated/macros.tex` defines the numbers the captions cite, as siunitx macros.
- The processor notes of `records/hardware/processors.txt` and the host record of the Pt(111) rerun go into `generated/hardware.json`.
- Git ignores `generated/redraw-host.json`, which describes the machine that last ran the script.

## Rules

`CONSTANTS.tsv` gives every number the script uses, with its derivation or its source.
`palette.py` derives the colours from those rules, and `python palette.py` prints each colour with its contrast and its nearest neighbour.
Every pair of identity colours, methods and elements together, differs by at least ΔE76 = 14.
That floor is the largest per-axis noticeable difference of Stone, Szafir and Setlur (2014) for a mark one third of a degree across.
The method colours are reserved for the methods themselves.
Shape, fill, hatching or lanes tell reactions, timers and atom classes apart.
The type is Atkinson Hyperlegible at 9.3 pt, and no text is smaller than 6.5 pt.
Each figure is 7 in wide, the double-column width of the American Chemical Society, and at most 600 pt deep.

## Timings

The standing rule for a timing claim is at least six interleaved runs, each in a fresh process, reported as the median and the interquartile range.
The right-hand panels of `pt_cells.pdf` meet it through a rerun of six timed passes after one warm-up pass, recorded in `records/periodic/rerun/`.
The other timings are deposit values with three samples or one.
Each figure and caption states its n, and no caption draws a timing claim from these values.

## The figures

- `reaction_geometries.pdf` shows four retained reactions as reactant, GPRidge saddle, product and comparator endpoint, with Wiberg bond colours, atom numbers and the mode and force lines.
- `reaction_hard_geometries.pdf` repeats those bond rules for the sulfolene and Grignard rows.
- `reaction_gallery_baker.pdf` draws the GPRidge saddle of every Baker reaction, with a formula title and a fragment line for each.
- `reaction_gallery_birkholz.pdf` does the same for the Birkholz reactions.
- `pt_structures.pdf` shows the matched Pt(111) starts, with the moving atoms hatched and the fixed atoms without an outline.
- `pt_calls.pdf` counts the evaluations of every Pt(111) start, with the medians and the one unconverged start.
- `pt_cells.pdf` sets the campaign calls of each Pt(111) start beside its rerun search time.
- `campaign-calls.pdf` splits the potential evaluations of each reaction into the search and the independent checks.
- `campaign-wall.pdf` gives the median and the range of three pipeline times for each reaction.
- `method_savings.pdf` compares the mean costs of GPRidge and each comparator on the reactions both accept.
- `paired_ratios.pdf` plots one comparator/GPRidge ratio per reaction, with the median and the count of ratios above 1.
- `performance_profiles.pdf` gives the Dolan-Moré profiles for force calls and search time.
- `method_acceptance_baker.pdf` traces the accepted fraction of the Baker reactions against search time and force calls.
- `method_acceptance_birkholz.pdf` repeats those curves for the Birkholz reactions.
- `method_cost_frontiers.pdf` plots mean calls against mean time on the reactions every method accepts, above the acceptance bars.
- `reaction_costs_baker.pdf` colours the Baker ratio of every pair on one logarithmic scale with a colourbar.
- `reaction_costs_birkholz.pdf` uses that scale for the Birkholz ratios.
- `catlearn_failures.pdf` follows the force and uncertainty ratios of the six CatLearn searches that reached the time limit.
- `dimer_force_convergence.pdf` traces the dimer forces down to the stored threshold.
- `component_breakdown-4x2-components.pdf` splits the time of the Grignard and oxirane runs into timer regions, with the bound 1/(1 - f) for each.
- `pop_efficiency-pop.pdf` gives the speedup and efficiency of all 6 fit layouts, with the factors from Tracking Application Live Performance (TALP) and the threshold of the Performance Optimisation and Productivity (POP) Centre of Excellence.
- `retained-strong-weak-0.5.0.pdf` plots the strong and weak scaling of the retained fits.
- `band-profile.pdf` draws the energy of the final band of the hydrogen cyanide (HCN) isomerization along the path, with its barrier.
- `band-landscape.pdf` places that band in the plane of reaction progress and orthogonal deviation.

The ratio figures divide the comparator cost by the GPRidge cost.
A count ratio above one favours GPRidge, and the time ratios support no timing claim.
`MISSING_DATA.md` lists the manuscript content that is not redrawn.
