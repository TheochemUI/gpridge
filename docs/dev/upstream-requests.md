# Upstream requests

Signatures gpridge would call, and does not have. Nothing in those
crates was patched from this tree. Pinned revisions are the wraps in
`subprojects/`.

## minimage

`mi_cell_from_con_box_exact` and `mi_unique_image_radius` are the
calls gpridge makes. They are not on minimage `3abded51`. The patch
is `subprojects/packagefiles/minimage/con-box-exact.patch`.

`mi_cell_from_con_box` evaluates `cos` of the angles. An angle that
compares equal to 90 does not come back as an exact zero, so the 25 Å
Baker box would no longer match `cellIsVacuumBox`. The exact entry
writes `+0.0` for that cosine.

```c
/* Angles in degrees, alpha, beta, gamma.
 * When an angle compares equal to 90.0, every entry it would have
 * filled with cos or a product of cos is +0.0, and each diagonal
 * entry is the corresponding length bit for bit.
 * Same status convention as mi_cell_from_con_box. */
int mi_cell_from_con_box_exact(const double *boxl,
                               const double *angles_deg,
                               struct mi_cell *out);
```

`uniqueImageRadius` is the half-altitude of the periodic rows. There is
no query for it.

```c
/* Writes the radius inside which a pair displacement has one nearest
 * image. Zero when the cell is not a periodic lattice. */
int mi_unique_image_radius(const struct mi_cell *simbox, double *out);
```

`minimage.hpp` has no type for `mi_pbc_cell`. Slabs and wires stay on
the C ABI (`mi_pbc_cell_from_ase`, `mi_displacement_euclidean_pbc`).

## linkcell

`lc_pairs_within_pbc` is the cutoff list gpridge calls, including an
open axis. It is not on linkcell `74a513cc`. The patch is
`subprojects/packagefiles/linkcell/pairs-pbc.patch`.

`lc_knearest` still takes a full cell, and a k-nearest row can be a
periodic image of the source atom. `mindist_interatomic` keeps the
minimage displacement and never pairs an atom with itself.

```c
/* pbc[k] nonzero means axis k is periodic.
 * closed nonzero keeps dist2 <= cutoff * cutoff.
 * exclude_self_images nonzero drops rows with i == j, including
 * nonzero shifts.
 * out == NULL is a count query. *n_out is the number of rows. */
int lc_pairs_within_pbc(const double *xyz, size_t n, const lc_cell *cell,
                        const int pbc[3], double cutoff, int closed,
                        int exclude_self_images, const int *mask,
                        double cell_hint, int half, lc_pair *out,
                        size_t cap, size_t *n_out);

/* out and out_d2 have length n * k. Unused index slots are -1.
 * exclude_self_images nonzero does not return a periodic image of
 * the source. */
int lc_knearest_pbc(const double *xyz, size_t n, const lc_cell *cell,
                    const int pbc[3], size_t k, int exclude_self_images,
                    const int *mask, double cell_hint, int *out,
                    double *out_d2);
```

`lc_vesin_neighbors` forwards an open axis by dlopening `libvesin.so`.
gpridge already links vesin from rgpot, so the open-axis list calls
that ABI directly.

## readcon-core

No gap. CON reads and writes go through `rkr_read_first_frame`,
`rkr_frame_to_c_frame`, and `rkr_writer_extend`. Per-axis fixed flags
are on `CAtom`; gpridge's configuration is all-or-nothing and says so
when it collapses them.

## rgmin

`rgmin_lbfgs_direction` is the two-loop `twoLoopRecursion` calls when
`USE_RGMIN` is on. It is not on rgmin `fb3a852` (ABI minor 36). The
patch is `subprojects/packagefiles/rgmin/lbfgs-direction.patch` and
bumps the minor to 37. A pair the curvature gate declines stays on
the in-tree loop. `rgmin_solver_search_direction` is a different
entry: its `H0` is the solver's gamma, not the caller's.

`feat/manifold-api` `ab25b486c7adceecb3ffc171737ba403507731a3` (ABI minor
41, on top of develop `49216bbc`) adds `rgmin_manifold_handle_t`, created
with `rgmin_manifold_stiefel`, `rgmin_manifold_spd` and
`rgmin_manifold_product`, and the C++ wrapper `rgmin::Manifold`. A header
that declares that minor uses those calls for the descriptor-metric step:
the Euclidean gradient is turned into the Riemannian gradient, the handle
retracts `-t` times that gradient, and momentum is moved with the handle's
transport. The step is not an `rgmin::Solver` iteration. The measured
build stays on develop's rgmin pin. That header has no manifold handle,
and the fit keeps the local QR retraction and the log-Euclidean
congruence step.

Gaps that are still open:

- The handle is not wired into `Solver`. A fit that wants L-BFGS, SR1 or a
  trust region on Stiefel times SPD still has to loop.
- `rgmin_lbfgs_direction` is the Euclidean two-loop product. It is not
  paired with an SPD handle.
- `rgmin_manifold_log` refuses any handle that contains a Stiefel factor,
  so there is no Stiefel logarithm.
- ABI 41 sits on `49216bbc`, which does not export
  `rgmin_minimize_scg_with_options` or `Solver::set_objective_roundoff`.
  Those are what the GP hyperparameter fit uses.

## rgsaddle

No missing entry point for the engines that already load
`librgsaddle`.

## rgpot

No gap for the production potentials. `RgpotFactory` constructs the
rgpot types. The C API analytic surfaces (uncutoff cluster LJ,
Muller-Brown, LEPS) are not rgpot potentials; `rgpot::LJPot` is a
cutoff pair potential.

`subprojects/packagefiles/rgpot/vesin-empty-reset.patch` is the empty
pair-list reset. The same fix is on rgpot `fix/vesin-empty-reset`
`9fe882a4` and is not on rgpot develop yet. Drop the overlay once that
commit is merged. Leave the patch in place until then.
