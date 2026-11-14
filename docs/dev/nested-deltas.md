# Nested deltas

Work is on `improve/nested-deltas`, branched from develop `80eed9493`.
`improve/linop-core`, `improve/structured-solves`, `improve/cs-datastructures`
and `improve/hmatrix` were not on `origin` when this branch was cut, so the
operators live in `gpr/ml/gp/NestedDelta` until those branches exist. This
slice does not add hierarchical compression, a general Krylov recycler, or a
new distance memoiser.

## Switch

The switch defaults to off. The campaign below is negative: nine cells took
more than two extra search calls, and the band GP/host time rose from 203.0 s
to 1071.9 s. `setNestedDeltaEnabled(true)` turns the path on.

When it is on, the serial factor path in `decomposeCovarianceMatrix`:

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

## Campaign

Same build of develop `80eed9493` and this branch, with the nested path
compiled in and switched on for the branch binary only.

- compiler: `g++` 13.3.0
- configure: `-Dwith_tests=true -Duse_readcon=true -Duse_anneal=enabled
  -Duse_highway=enabled -Duse_rgpot_uma=true -Duse_openblas=true
  -Duse_capnp=true -Drgpot:with_rpc=true --buildtype=release`
- BLAS: OpenBLAS 0.3.26, static `libopenblas.a`, plus `liblapacke.a` 3.12
  because that Debian archive does not export `LAPACKE_*`. `EIGEN_USE_BLAS`
  and `EIGEN_USE_LAPACKE` are set. One process.
  `OPENBLAS_NUM_THREADS=1`, `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`.
  The published `--linalg-threads 2` and `--kernel-threads 1` are unchanged.
- torch 2.14.1+cpu, metatensor-torch 0.10.8, metatomic-torch 0.1.19,
  vesin 0.6.2, Cap'n Proto 1.5.0, HDF5 1.10.10, Highway 1.0.7
- rgpot `e75577bd` (UmaPot fixed-shape). The vesin null-pointer patch is
  already in that commit, so the wrap no longer carries it.
- `rgsaddle` `5e2194f` built with `--features capi`. `RGSADDLE_LIBRARY`
  points at that `librgsaddle.so`.

Baker bands use the published argv, including `--converged-force 0.0514221`.
Grignard and oxirane bands keep the published `--converged-force 0.1`. The
dimer `params.bin` is written from `umaRuns/params/birkholz_dimer.toml` with
the reactant cell and `finalConvergenceForce` 0.0514221. The saddle starts
from this binary's band: last `Max-energy image index`, positions from
`band.h5` `/converged/<k>/positions`, unit central-difference tangent.
Search calls for a band are `Oracle calls (to convergence)`. Search calls
for a dimer are `Oracle calls (dimer total)` minus the Cartesian stencil.
Certificate calls are the band validation stencil plus the dimer stencil.
Wall time is the process wall.

| cell | develop search | branch search | develop certificate | branch certificate | develop wall s | branch wall s | develop GP/host s | branch GP/host s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 01_hcn | 26 | 24 | 18 | 18 | 1.0 | 1.3 | 0.289 | 0.494 |
| 02_hcch | 32 | 29 | 24 | 24 | 1.1 | 2.0 | 0.331 | 1.010 |
| 03_h2co | 52 | 176 | 24 | 24 | 2.5 | 307.0 | 1.574 | 304.491 |
| 04_ch3o | 31 | 30 | 30 | 30 | 1.3 | 2.0 | 0.422 | 0.931 |
| 05_cyclopropyl | 58 | 57 | 48 | 48 | 7.1 | 35.5 | 4.955 | 33.342 |
| 06_bicyclobutane | 48 | 48 | 60 | 60 | 6.0 | 12.3 | 3.193 | 9.298 |
| 08_formyloxyethyl | 50 | 110 | 60 | 60 | 7.0 | 299.5 | 4.067 | 295.057 |
| 09_parentdielsalder | 44 | 55 | 96 | 96 | 17.8 | 37.0 | 9.304 | 28.537 |
| 10_tetrazine | 28 | 39 | 48 | 48 | 2.3 | 5.7 | 0.698 | 3.887 |
| 11_trans_butadiene | 22 | 22 | 60 | 60 | 2.5 | 2.5 | 0.243 | 0.219 |
| 12_ethane_h2_abstraction | 72 | 72 | 52 | 48 | 9.9 | 42.8 | 7.536 | 40.325 |
| 13_hf_abstraction | 33 | 46 | 48 | 48 | 2.3 | 4.2 | 0.753 | 2.287 |
| 14_vinyl_alcohol | 39 | 33 | 42 | 42 | 2.0 | 2.8 | 0.716 | 1.343 |
| 15_hocl | 28 | 28 | 24 | 24 | 1.0 | 1.3 | 0.251 | 0.410 |
| 16_h2po4_anion | 34 | 33 | 42 | 42 | 2.0 | 5.6 | 0.726 | 4.062 |
| 17_claisen | 44 | 45 | 84 | 84 | 12.3 | 16.9 | 5.784 | 10.982 |
| 18_silylene_insertion | 40 | 49 | 66 | 66 | 6.0 | 10.0 | 2.602 | 6.489 |
| 19_hnccs | 90 | 106 | 30 | 30 | 6.1 | 101.7 | 4.723 | 99.967 |
| 20_hconh3_cation | 34 | 36 | 46 | 42 | 2.2 | 4.0 | 0.767 | 2.498 |
| 21_acrolein_rot | 35 | 35 | 48 | 48 | 2.9 | 7.5 | 1.169 | 5.776 |
| 22_hconhoh | 33 | 35 | 42 | 42 | 2.0 | 3.6 | 0.609 | 2.237 |
| 23_hcn_h2 | 39 | 38 | 30 | 30 | 1.9 | 12.8 | 0.999 | 11.779 |
| 24_h2cnh | 33 | 37 | 30 | 30 | 1.4 | 3.7 | 0.449 | 2.638 |
| 25_hcnh2 | 70 | 43 | 30 | 30 | 4.7 | 10.4 | 3.388 | 9.258 |
| 11_grignard | 587 | 572 | 223 | 223 | 485.8 | 531.7 | 92.855 | 149.467 |
| 16_oxirane | 367 | 539 | 163 | 163 | 165.8 | 210.5 | 54.575 | 45.091 |

Grignard and oxirane search counts add the band and the dimer. Their
certificate count is the dimer stencil (223 and 163); the band validation
count was 0. GP/host is the band figure. The dimer log does not print
`GP/host time`. Grignard dimer totals were 769 (develop) and 747 (branch);
oxirane 483 and 658. The result is negative, so the switch stays off.
