# Upstream requests

Signatures gpridge would call, and does not have. Nothing in those
crates was patched from this tree. Pinned revisions are the wraps in
`subprojects/`.

## minimage

`mi_cell_from_con_box` evaluates `cos` of the angles. An angle that
compares equal to 90 does not come back as an exact zero, so the 25 Å
Baker box would no longer match `cellIsVacuumBox`. gpridge keeps that
one branch.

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

`lc_pairs_within` and `lc_knearest` take a full cell. A slab is not a
full cell. The cutoff is strict (`dist2 < cutoff * cutoff`), and a
k-nearest row can be a periodic image of the source atom. The spline
skin and `mindist_interatomic` keep `dist2 <= reach^2` and never pair
an atom with itself.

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

This request goes to rgmin. `rgmin_solver_search_direction` writes
`-g` when the session has no pairs. The band and dimer L-BFGS apply a
scalar `H0`, and sometimes a caller-supplied operator, including on
empty history. They also form the direction from a subset of the stored
pairs. Once rgmin takes that `H0`, gpridge deletes
`gpr/optimization/LBFGS.cpp:twoLoopRecursion` and the callers.

```c
/* s and y are n_pairs * n, oldest pair first. rho has n_pairs entries;
 * NULL computes 1/(y·s) and refuses a non-positive product.
 * dir has n entries and receives d = -H g.
 * H0 is h0 * I, including when n_pairs == 0. */
rgmin_status_t rgmin_two_loop(const double *s, const double *y,
                              const double *rho, size_t n_pairs, size_t n,
                              const double *grad, double h0, double *dir);

typedef void (*rgmin_h0_fn)(void *user, const double *v, double *out,
                            size_t n);

/* apply_h0 replaces h0 * I. The pair loop is the same. */
rgmin_status_t rgmin_two_loop_h0(const double *s, const double *y,
                                 const double *rho, size_t n_pairs, size_t n,
                                 const double *grad, rgmin_h0_fn apply_h0,
                                 void *user, double *dir);
```

## rgsaddle

No missing entry point for the engines that already load
`librgsaddle`. The in-tree two-loop above is the blocker for the other
band steppers, and it belongs on rgmin.

## rgpot

No gap for the production potentials. `RgpotFactory` constructs the
rgpot types. The C API analytic surfaces (uncutoff cluster LJ,
Muller-Brown, LEPS) are not rgpot potentials; `rgpot::LJPot` is a
cutoff pair potential.
