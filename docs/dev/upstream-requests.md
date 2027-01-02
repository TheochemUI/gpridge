# Upstream requests

Signatures gpridge would call and the pinned crate does not have, and
the state of each overlay. Nothing in those crates was patched from this
tree except through the files under `subprojects/packagefiles/`. Pinned
revisions are the wraps in `subprojects/`.

## minimage

No gap. The pin is `a65d6ff7` (`subprojects/minimage.wrap`). It provides
`minimage_cell_from_con_box_exact` and `minimage_unique_image_radius`, which gpridge
calls from `managers/io/ReadConLoader.cpp` and `gpr/auxiliary/MinImage.h`.
`subprojects/packagefiles/minimage/install-as-subproject.patch` turns
the subproject install on. The pin otherwise skips headers, the library
and `minimage.pc` whenever it is a subproject, and the installed C++
headers include `<minimage.h>`. No source in the crate is patched.

`minimage_cell_from_con_box` evaluates `cos` of the angles. An angle that
compares equal to 90 does not come back as an exact zero, so the 25 Å
Baker box would no longer match `cellIsVacuumBox`. The exact entry
writes `+0.0` for that cosine, and gpridge calls it.

`minimage.hpp` has no type for `mi_pbc_cell`. Slabs and wires stay on
the C ABI (`minimage_pbc_cell_from_ase`, `minimage_displacement_euclidean_pbc`).

## linkcell

The cutoff list is on the pinned linkcell `216df974`
(`subprojects/linkcell.wrap`), main after PR #38. That revision is the
merge of PR #39, and `f345776` is the merge of PR #38.
A fully open cell calls `pairs_open` (`lc_pairs_open`). A periodicity mask calls
`pairs_within_pbc` (`lc_pairs_within_pbc`). The open stencil depends on
the cutoff and bin edge alone and its rows are clipped to each frame, so
band images that occupy different bins reuse it. The wrap patches the
OpenMP link: linkcell's own runtime discovery when `use_openmp` is on, and
no OpenMP reference when it is off. The fused k-nearest region is the only
code that changes. Rayon stays.

`lc_knearest` still takes a full cell, and a k-nearest row can be a
periodic image of the source atom. `mindist_interatomic` keeps the
minimage displacement and never pairs an atom with itself.

```c :eval no :why proposed declaration for a sibling crate, not code of this repository
/* out and out_d2 have length n * k. Unused index slots are -1.
 * exclude_self_images nonzero does not return a periodic image of
 * the source. */
int lc_knearest_pbc(const double *xyz, size_t n, const lc_cell *cell,
                    const int pbc[3], size_t k, int exclude_self_images,
                    const int *mask, double cell_hint, int *out,
                    double *out_d2);
```

## readcon-core

No gap in the calls gpridge makes. CON reads and writes go through
`rkr_read_first_frame`, `rkr_frame_to_c_frame`, and `rkr_writer_extend`.
Per-axis fixed flags are on `CAtom`; gpridge's configuration is
all-or-nothing and says so when it collapses them.

The wrap applies two overlays from `subprojects/packagefiles/readcon-core/`.
`use-cxx-for-libstdcxx.patch` asks the configured `CXX` for the directory of
libstdc++ before the `g++` of the host. `zlib-fdopen-on-darwin.patch` adds
`-Dfdopen=fdopen` to the `CFLAGS` of cargo for a Darwin target. `chemfiles-sys`
0.10.41 compiles its own zlib 1.2.11 whenever it cannot download the prebuilt
chemfiles archive. On macOS that zlib replaces `fdopen` by `NULL` unless a macro
has the name, and the `<stdio.h>` of a current SDK then does not parse.

## rgmin

`rgmin_lbfgs_direction` is the two-loop `twoLoopRecursion` calls. The pin is
`subprojects/rgmin.wrap` revision `4a1bc661`, the tag v1.7.0 (ABI 1.78, layout
revision 7). That revision carries the HiGHS callback wrapper, the
caller-rho pair push and the SCG plateau stop, and it computes the FIRE
fill step cap with iterators. It still carries the roundoff window under every
acceptance and the L-BFGS plateau stop. A one-shot `maxiter` of 0 is zero iterations. The L-BFGS
plateau runs only in a `Solver::step` loop whose session budget is 0,
after `max(n, 2)` accepted steps inside the roundoff window and the
`sqrt(eps)` gradient band, and reports `RGMIN_STOP_STEP_TOLERANCE`.
A MAP fit still requests no energy acceptance and does not select the
capped eOn step. `RgminOpt` keeps that step loop and ends the fit on
that stop. `rgmin_minimize_scg` still reads 0 as unlimited and stops
its own plateau inside the one-shot, so SCG keeps passing the settings
budget. `RgminLbfgs` passes 0 through as zero one-shot iterations.
Callers pass the settings budget, 400 unless a test sets another
value, and a damping limit below `1e100`. Pairs go in through
`rgmin_lbfgs_pairs_push_rho`. A failed call throws
`rgmin_last_error()` and does not run another two-loop. A pair the relative check declines (`stored == 0`) is omitted.
`twoLoopRecursion` does not keep a second recursion. Until
`rgmin_lbfgs_pairs_push_rho` accepts a caller-supplied positive finite
`rho` without the `1e-8` relative-curvature check, a pair below that
threshold is left out of the direction.

For Saddle, already sent, not pushed: `LbfgsPairs::push_rho` at `4d516643`
still runs `stored_pair`, which declines `s·y <= 1e-8 ||s|| ||y||`
before it stores the caller's `rho`. The 0.5 handle
(`rgmin_lbfgs_pairs_push` with a `rho` argument, `aa9495dc`) stored
that `rho` whenever it was finite, and its direction started at
`q = -g` with index-order dots `sum_i a_i b_i` and no trailing
negation. That is the recursion `twoLoopRecursion` holds the rhos
for. The 0.6 direction starts at `+g`, dots with `vecops::dot` (an
eight-partial tree), and negates at the end. For a pair the check
keeps, those associations agree to about one ulp. For a pair it
drops, the update loses that pair. Pt island `product_44` separates
at outer step 4 by `1e-7` in `F_last` (`0.0795507` versus
`0.0795506`) and the worst image then flips. The same association
moves two cells of the paper's 0.5.0 UMA band argv (gp_oie, 18 images,
`rg-lbfgs`, `rgmin:lbfgs`, seed 42, one thread, `OPENBLAS_CORETYPE`
Cooperlake). Develop `d8476290e` at `aa9495dc` and this pin both
certify all 26. Baker `19_hnccs` matches through outer 0, including
the length scales. At outer 1 the max GP force differs in the last
printed digit (`37.1853` versus `37.1852`) while those scales still
match. At outer 5 the band takes 32 inner steps versus 31, and the
pin then uses 93 calls against 74. Both certify, at 0.718336 eV and
0.71775 eV. Birkholz `11_grignard` also matches through outer 0. The
next band relaxation converges in 118 steps on image 14 and in 114
steps on image 15. The certified barriers are 1.61453 eV in 45 calls
and 1.55653 eV in 49 calls. On `fix/highs-capi-callback-060`, `src/lbfgs` is unchanged from `4d516643`
to `4ee5151`, so the split measured there is the 0.6 two-loop against `aa9495dc`,
not the SCG plateau stop. `push_rho` should keep
a caller-supplied finite positive `rho` whenever `s·y` is finite and
positive, and the two-loop dots should be the index-order sum. The
`1e-8` check belongs to `push`, where rgmin itself accepts the pair.
`rgmin_solver_set_highs_callback` takes the C function and user pointer
and wraps them in `HighsCallback::new` inside rgmin, so gpridge does not
patch that entry.
`rgmin_solver_search_direction` is a different entry: its `H0` is the
solver's gamma, not the caller's.

## rgsaddle

The revision in `subprojects/rgsaddle.wrap` provides the IRC controls for MorokumaExtended.
These include an adaptive Morokuma length, a kick length separate from `dx`, `RGSADDLE_FORCE_MW_L2`, and `dr`, `krylov_dim`, and `eigen_kind` on `rgsaddle_irc_create_from_surface`.
The build links `rgsaddle_irc_set_lengths` with the other IRC entry points.
The launch mode is still the lowest mode. The Morokuma 8 dx reversal
keeps a restored geometry only when that force is inside the tolerance;
otherwise the predictor-corrector continues.

## rgpot

No gap for the production potentials. `RgpotFactory` constructs the
rgpot types. The C API analytic surfaces (uncutoff cluster LJ,
Muller-Brown, LEPS) are not rgpot potentials; `rgpot::LJPot` is a
cutoff pair potential.

The revision in `subprojects/rgpot.wrap` includes `b2e852fe`
(`fix(vesin): do not poison a null pairs pointer`), so
the empty pair-list reset needs no overlay.

`45701c94` (`fix(export): make the AOTI package export deterministic`)
is an ancestor. `scripts/export_uma_aoti.py` calls
`torch.use_deterministic_algorithms(True)` for the compile, and
`tests/test_export_aoti_deterministic.py` is in that revision. Inductor
bakes the export thread count into each OpenMP region. An accumulating
`index_put` inside one becomes float `atomic_add`, so a package minted
with `OMP_NUM_THREADS` above 1, or unset, by an exporter without
`45701c94` returns different forces for one geometry on every call,
whatever `--kernel-threads` gprn passes. A package minted with
`OMP_NUM_THREADS=2` made `birkholz/10_ene` take 31 to 36 calls. With
that export it takes 35 calls on every run. The wrap needs no overlays.
rgpot exports the engine ABI header and uses the scalar exponential from
rgsafemath. The schema in rgconf matches the revision in rgpot's
`CppCore/rgpot/rpc/schema.pin`.
`aoti-deterministic-export.patch` is still in
`subprojects/packagefiles/rgpot/` and does not apply to this pin.
`eafe6c7a` is an ancestor and does not contain `45701c94`.
