Distances take the minimum image along the periodic axes of a slab or a
wire only. A cell row of zeros is an open axis: `geometry::PairBox` builds a
minimage `mi_pbc_cell` for such a cell, takes the nearest image over the
lattice of the other rows and none along the open ones, and every distance,
descriptor and pair-cutoff consumer reads the mask from the cell it already
receives. A cell with three nonzero rows keeps the `mi_cell` path bit for
bit. `subprojects/minimage.wrap` and the CMake fallback pin minimage main at
bc7780d. `InputParameters::cell_periodic` (default all periodic) zeroes the
rows of the open axes when the GP takes its cell.
