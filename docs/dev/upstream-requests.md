# Upstream requests

Gaps found while calling LODE crates through their public APIs. gpridge
does not reimplement those algorithms. The neighbour-list replacement of
gpridge's own wrapping code is out of scope for this note; that work is
`improve/use-lode-crates`.

## linkcell

`linkcell::knearest` / `lc_knearest` searches a periodic 3D cell. The
walk, the SIMD fold, and the orthorhombic distance are inside the crate.
A caller that already has points in a periodic parallelepiped gets the
same neighbour set as a minimum-image distance from minimage: checked in
`SparsePrecision.LinkcellKnnMatchesMinimage` and
`SparsePrecision.LinkcellPairsMatchShiftedMinimage`.

Vecchia conditioning sets for the training geometries are not that
search. Each geometry is a point in the 3N Cartesian coordinates of the
molecule, or in the inverse-distance features of Sexpat, and the cell is
the 25 Å vacuum box rather than a periodic lattice. `lc_knearest` does
not take a width other than 3, and it does not take a caller distance.
The conditioning sets are therefore a direct distance matrix on those
coordinates. That is not a second linked-cell walk.

Requested, if linkcell wants to own those sets: a k-nearest entry whose
rows have width `d` (Euclidean, no cell), or an explicit note that the
crate stays 3D and periodic. Until then gpridge will not call
`lc_knearest` for a configuration-space neighbour set.

`pairs_within` returns the caller's shift `S` and a squared distance.
The distance of that same shift is `mi_dist2_shifted_many`. No further
entry is required for that check.

## minimage

`mi_dist2`, `mi_dist2_many`, and `mi_dist2_shifted_many` are the
periodic distances used next to linkcell in the tests above. The same
limit applies: a 3N geometry is not a point in the cell, so the
configuration-space distance is not an `mi_*` call. Vacuum boxes stay
off `mi_*`, which is the rule already in `gpr/auxiliary/MinImage.h`.
