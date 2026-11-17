# Solve-less GP measurement

This is a negative-result record for `improve/solve-less`.  The valid
measurement base is `0214858efdfc81247ca48aef9f92f8c19ca365e0`, which contains
the attribution rewrite at `1f6fc7065`.  A first replay from the stale VM
snapshot (`59e94f7de`) was discarded before making any decision.  Develop
advanced after measurement to `9e0de45be2f6c75453a9fe6a9997d3179be93699`; the
intervening changes affect random features, CUDA, documentation, and install
checks, none of which is selected by the archived MAP runs.  The branch was
fast-forwarded, the full Meson and Python suites were rerun after the code
changes, and the final documentation/install changes were checked directly.

All runtime measurements use the archived `uma-s-1p1` omol packages from
Zenodo 10.5281/zenodo.23776354, checkpoint
`07068e9c76702ca173d13155095f2117c1b327ec228557e64cd2709c777b824a`,
one process, one core, and one thread in every thread pool.  The force
tolerance is unchanged at 0.0514221 eV/A.  No xtb or GFN2 calculation was
run.

## Develop profile

Run 1 was profiled at 250 Hz on core 2.  Run 2 was unprofiled on core 4.
The phase timers are whole-suite totals over 44 cells.

| Phase (seconds) | profiled r1 | plain r2 |
| --- | ---: | ---: |
| Search | 446.145 | 438.159 |
| IRC | 1115.426 | 1155.993 |
| Oracle | 95.872 | 92.576 |
| GP/host | 350.272 | 345.582 |
| Dense factor | 44.541 | 44.094 |
| Triangular solve | 162.229 | 160.062 |
| Kernel assembly | 22.689 | 22.325 |
| Hyperparameter gradient | 11.722 | 11.632 |
| Predict | 127.858 | 125.061 |
| Variance | 108.289 | 105.788 |
| Conditioning | 57.888 | 57.093 |

This confirms the earlier split: the dense triangular solve is the largest GP
kernel, and variance remains most of prediction.  The gperftools aggregate has
1561.45 seconds of samples; shared UMA AOT libraries were gone by report time,
so the stable phase and kernel timers above are the useful symbol-level split.

Current `develop` produces 1881 oracle calls to convergence in both replays,
not the historical 1919 stated in the gate.  The two current runs nevertheless
match in all 44 comparison rows, including byte-identical `band.con` and IRC
certificate records.  This count discrepancy is develop behavior, not a
candidate result: no production candidate was applied.

## Candidate ceilings

The selection threshold is the 170.4-second develop seed-to-seed search spread
recorded by PR #222.

| Candidate | Optimistic search ceiling | Decision |
| --- | ---: | --- |
| Exact incremental append with the count-dependent nugget | 57.9 s (delete all conditioning) | stop |
| A blocked variance TRSM | 99.6 s (delete 92% of all variance time) | stop |
| Gradient-block solve reduction | 151.8 s (best-case nonlinear triatomic compression) | stop |
| Any triangular-solve-only method | 162.2 s (delete every solve) | stop |

The incremental Cholesky path already appends exactly when the kernel
parameters and regularization are unchanged.  It deliberately rejects the
principled nugget.  Here its coefficient is `eta = n / (kappa_max - 1)` and it
is applied as `eta * diag(K)`.  Appending observations therefore changes every
old diagonal by a nonzero diagonal matrix.  That correction has old-system
rank, so rank updates are cubic rather than a cheap rank-k border operation.
Factoring without the nugget merely moves the same full-rank diagonal
correction into the solve.

Variance also already reaches the backend as one matrix right-hand side:
`calculateVariance` calls `quadraticDiagonal(KK)`, which calls
`forward_solve_mat_colwise_squared_norm`, which calls the matrix
`forward_solve_mat`.  The serial Eigen backend therefore does not issue one
TRSV per column.  A balanced one-thread comparison of the production-like
Eigen matrix solve and linked `DTRSM` at order 820 with 1722 right-hand sides
gave mean times 1.814195 s and 1.813176 s respectively.  The ratio-of-means
gain is 0.056%, with relative output difference
`1.8713360975086711e-16`; it is not useful headroom.

For gradient structure, an exact rigid-mode basis still has to carry the
full-rank likelihood/nugget diagonal.  Even granting a free Woodbury
formulation, all 44 cells have at least three atoms.  The most favorable
nonlinear triatomic retains 4 of 10 energy-plus-gradient channels.  Treating
every solve as cubic gives the deliberately optimistic saving
`162.229 * (1 - (4/10)^3) = 151.8` seconds.  Real cells are larger and incur
basis transforms, so this is an upper bound.

No candidate exceeds 170.4 seconds.  No GP production behavior was changed,
and no fail-before behavior test was therefore applicable.  The only code
addition is the standalone blocked-solve measurement target and its raw CSV.

## Gates and hashes

| Run | Core | Calls to convergence | Search s | Compared rows | Differing | CSV sha256 |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| develop profile r1 | 2 | 1881 | 446.145 | 44 | 0 | `8af81d336235f418b12c6f99ee301f304fe513948eb1465849b3bc7cc6eff4f3` |
| develop plain r2 | 4 | 1881 | 438.159 | 44 | 0 | `26446158c018c6b09ae68ee16b5978a5d773011cc9e8832ff20d3eb49bafa17f` |

Profile CSV hashes:

- r1: `f29646952a480575e5baf76aa632a00c5d14c019a899fd3b59301de5bdca79f8`
- r2: `b5705fa881bca966b62dca225c263dd2926f1ce301f0f7e9b9cc77ea852f96a4`
- blocked TRSM:
  `dca9e7c34bbd8df7988e235ec78f0151c1341c2259d628a1582e0abd158cd551`

The rounding-level Rohit gate was not entered because no candidate passed the
ceiling gate.  Its rule inputs were frozen before the valid develop replay:

- `compare_perturbed.py`:
  `18dcf44c8ce337d0bba099ed7299305f357a79cf90e3a80a1ab739df7634d9a6`
- `perturb_uma_cells.py`:
  `f3b06f9807ce887940d7409c4f7c3335e29e4a64f0270b68bc090c4fca2c8c38`
- `endpoint_scales.py`:
  `738dadcdfe72497168d4f6b2b35ea6b7aa8983ab70265ea140729580c914c680`
- `scales.json`:
  `ab632b24787197d5ec414f66f956e90e722de6a25abe90bf01ba3daab54ca84c`

Final verification:

- Meson on `6965daddb`: 389 passed, 0 failed.
- pytest on `6965daddb`: 926 passed, 20 skipped, 17 subtests passed.
- Changed quickstart and install-consumer checks on final `9e0de45be`: passed.
- Standalone blocked-solve target: built and ran with one thread.

Develop SHA before/after the final fast-forward check:
`0214858efdfc81247ca48aef9f92f8c19ca365e0` /
`9e0de45be2f6c75453a9fe6a9997d3179be93699`.
