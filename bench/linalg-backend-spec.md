# Spec for BenchBot: CPU default vs Kokkos host vs Kokkos device

Not run by the author. Rules: no timing or call benchmarks outside BenchBot.

* Base: `749c0c58d` (develop with the Kokkos retained-factor workspace,
  immutable `KokkosFactor`, device-owned dense and molecular posteriors,
  `benchmarks/bench_dense_backend.cpp` and
  `benchmarks/bench_molecular_posterior.cpp`). The default (Eigen) arm's bits
  are identical to the base's.
* Candidate: the series head named in the handoff report (code is identical
  to the commit this file sits on; this file is documentation).
* Knob: `-Dlinalg_backend` at configure time. Arms:
  1. `eigen` (default build, `-Duse_openblas=true`, as `bench/determinism/build_uma.sh`).
  2. `kokkos`, host execution space: Kokkos built with Serial only, one thread.
  3. `kokkos`, host execution space: Kokkos OpenMP, `OMP_NUM_THREADS=1`,
     `OMP_PROC_BIND=false` (single-threaded for the oracle gate).
  4. `kokkos`, device execution space (CUDA or HIP), one device, same host
     thread count 1. Needs `KokkosKernels_ENABLE_TPL_CUBLAS` or `ROCBLAS` and
     cuSOLVER or rocSOLVER (`meson.build` checks).
  Record `gpr_backend_name()`, the Kokkos version, the execution space and the
  device model with each result.

What this spec does not repeat: the per-operation timing of the selected
backend, the stateless against retained-factor comparison and the transfer
byte counters are `benchmarks/bench_dense_backend.cpp` (target
`bench_dense_backend`, built when `linalg_backend` is not `scalapack` or
`slate`). The complete molecular posterior pipeline on the device (descriptors,
conditioning, prediction, transfer bytes) is `benchmarks/bench_molecular_posterior.cpp`
(`bench_molecular_posterior ATOMS GEOMETRIES`, Kokkos builds only). Part C uses
both as they are.

## Part A: arithmetic gate (before any timing)

Arm 1 against base, default build: `bench/determinism` (44 cells, 1881 calls,
`compare.py` differing 0). Arms 2-4 are `Unconstrained` (BackendTraits) and
do not reproduce arm 1 bitwise; gate them statistically with
`perturb_uma_cells.py` seeds 0-5 and `compare_perturbed.py` (same IRC end
bond graphs, energy and RMSD window the force tolerance implies, no cell with
fewer connected certificates). Convergence criterion `--converged-force
0.0514221` (eV/A) in every arm.

## Part B: per-step overhead of the whole search (the question)

Cells: the 44 UMA cells of `bench/determinism/cells.txt` with the replay
overrides of `run_uma_cells.py` (`--max-wall-seconds 600`, serial, UMA
`uma-s-1p1`, task `omol`, `--linalg-threads 1 --kernel-threads 1`, one core
per cell, every pool at one). n >= 6 repetitions per cell per arm, arms
alternated inside each repetition, fresh process per cell, one cell at a time.

Per cell and arm record, from the `GP kernel times` line and the phase timers:
factor wall, solve wall, per-oracle-call host time, oracle calls, total
search time (600 s budget includes the IRC certificate). Overhead per step =
(search time - oracle time) / oracle calls. For arm 4 also record bytes
copied host to device and device to host per step with the profiling
`deep_copy` hooks or `nsys`/`rocprof`; compare them with the
`factor_upload_bytes`, `rhs_upload_bytes` and `result_download_bytes` columns
of `bench_dense_backend` at the same N, which count only the workspace's own
copies.

## Part C: component scaling with N

1. `bench_dense_backend order rhs_columns repeats` for each arm with `order`
   in {250, 500, 1000, 2000, 4000} (the program accepts up to 4096, at most
   512 right-hand sides, 100 repeats), `rhs_columns` in {1, 3 N_atoms of the
   cells} and `repeats` >= 6. Its rows (`eigen_host`, `<backend>_stateless`,
   `kokkos_workspace`; `factorization`, `covariance_solve`,
   `variance_diagonal`) are the comparison; keep them unaltered.
2. What it does not measure, to run with the `bench/omp/cell.cpp` pattern
   (one process per N, fixed hyperparameters on the training sets of the
   cells): N above 4096 while the covariance (8 N^2 bytes) fits in memory,
   until the device arm is out of memory (record the last N); covariance
   assembly; the append of 1, 8 and 64 rows to the factor; and the
   species-environment block assembly of `EnvironmentKokkosAssembly` against
   the host work items on the same pair batches.
3. Report the crossover N* where arm 4 factor time falls below arm 1 (the
   output of the study, not an input); medians of three or more runs.

## Acceptance criteria

1. Part A passes in every arm (arm 1: byte-identical, 44/44 and 1881/1881).
2. For a claim that a Kokkos arm is faster on a cell: oracle calls over all
   cells and seeds not larger, search time lower by more than the base arm's
   per-seed spread (the `compare_perturbed.py` rule).
3. For the overhead and scaling parts: report medians, spread and the number
   of repetitions; a Kokkos arm is "no overhead regression" when its per-step
   overhead is within the arm-1 spread at every N below N*; no tolerance is
   fixed in advance because N* is measured.
4. Arithmetic: every Kokkos unit test passes on the device arm's build,
   including `test_kokkos_backend`, `test_kokkos_resident`,
   `test_kokkos_resident_lifetime`, `test_kokkos_lifetime`,
   `test_kokkos_posterior` and `test_environment_kokkos_assembly`.
