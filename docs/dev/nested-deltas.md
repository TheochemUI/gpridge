# Nested deltas

Work is on `improve/nested-deltas`, branched from develop `80eed9493`.
`improve/linop-core`, `improve/structured-solves`, `improve/cs-datastructures`
and `improve/hmatrix` were not on `origin` when this branch was cut, so the
operators live in `gpr/ml/gp/NestedDelta` until those branches exist. This
slice does not add hierarchical compression, a general Krylov recycler, or a
new distance memoiser.

## What is on by default

The serial factor path in `decomposeCovarianceMatrix`:

- If the permuted design, noise, constant term and hyperparameters match the
  cached factor, that factor is reused.
- If only some rows moved and the hyperparameters did not, the new kernel is
  assembled with unmoved pair tiles copied from the previous Gram, and the
  factor is updated by a signed block update. The update is kept only when a
  probe residual `||K x - b|| / ||b||` is at most `1e-12`. Otherwise the dense
  factor is used.
- If the design is unchanged and a hyperparameter step leaves the old factor
  within a column residual of `1e-12`, the factor is kept. A larger step is
  refactorised.
- On a posterior rebuild (`updateModelWithFullData`), if some bandwidth
  `k <= 3` along the stored observation order holds all but `1e-12` of the
  squared mass, LAPACK `dpbtrf` factors that band and iterative correction
  against the full matrix is accepted when its residual is at most `1e-10`.

Unmoved query positions reuse the previous mean and variance. The dimer
entry `adoptBandPosteriorForDimer` records that an attached model already
holds the band factor and alpha. `AtomicDimer::initialize` calls it for an
external GP, and when the handed rows are that factor's energy block it
marks them optimized so the first refit does not rebuild the factor.

Outer iterations log `nd_moved_1e-4`, `nd_moved_1e-2`, `nd_added`,
`nd_dtheta`, `nd_gram_k1`, `nd_fac_k1`, `nd_arc_k1`, and the reuse counters,
plus `pt_cross` for `K(x*, X)` assembly.

`tests/test_nested_delta` checks the signed update, the banded correction, the
hyperparameter perturbation solve, and a GP against a model with the nested
path switched off.

## How a saddle measurement has to be taken

The Birkholz `gprd.argv.json` files point at deposited `pos.con` geometries
that are already under `0.0514221` eV/A. Running those argv files verbatim
returns at once. The figures 236 (Grignard s42) and 168 (oxirane s42) count
the Cartesian certificate stencil, 223 and 163 plus the probes, not a search.

The saddle stage has to start from a band this same binary just computed:

1. Run the published `gprn.argv.json` with only the launcher and the paths
   changed. Keep `--seed 42`, the force tolerance, the image count and the
   other tokens.
2. Read the last `Max-energy image index` from that run's log. That is the
   rule in `HaoZeke/gpridge_repro` `umaRuns/workflow/scripts/run_native_case.py`
   (`band_peak`) and in `umaRuns/workflow/scripts/birkholz_dimer_guess.py`.
   An endpoint index is not a barrier and is not patched.
3. Write `pos.con` from that image. Write `direction.dat` as the unit tangent
   `(R_{k+1} - R_{k-1}) / ||R_{k+1} - R_{k-1}||`. The native rule reads the
   positions from `band.h5` `/converged/<k>/positions`. The guess script reads
   the multi-frame `band.con` that `--write-con` emits. The published argv
   writes both.
4. Write `params.bin` the way `run_native_case` does for a single-ended
   Birkholz cell: the campaign toml, the reactant cell, and the manifest force
   tolerance, through `schema/gprd_params.capnp`. Do not reuse the deposited
   `pos.con`.
5. Run `gprd` with every other token from the published `gprd.argv.json`
   unchanged, and with `--pos`, `--orient` and `--config` pointed at those
   three files.

Report dimer search calls and certificate calls separately. Baker band call
counts move between builds (ethane has been 72, 83, 238 and 531), so the only
baseline is a rerun of develop `80eed9493` with the same binary options, the
same BLAS, the same thread settings and the same compiler.

## What was run here

The unit tests were built and passed on this machine:

- compiler: `g++` 13.3.0
- BLAS/LAPACK: OpenBLAS 0.3.26 (`libblas.so.3` and `liblapack.so.3` from
  `openblas-pthread`), `dpbtrf_` / `dpbtrs_` taken from that LAPACK
- one process; the meson test environment sets `OPENBLAS_NUM_THREADS=1`,
  `OMP_NUM_THREADS=1` and `MKL_NUM_THREADS=1`
- configure: `-Dwith_tests=true -Duse_readcon=false -Duse_anneal=disabled
  -Duse_highway=disabled -Duse_rgpot_uma=false -Duse_openblas=false
  -Duse_capnp=false -Duse_hdf5=false`

That build does not contain the UMA oracle or a C-API `librgsaddle.so`, so it
cannot run the published argv. No Grignard, oxirane, Baker or Birkholz
before/after call counts or wall times were measured. None are reported.
