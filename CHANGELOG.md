# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project uses [towncrier](https://towncrier.readthedocs.io/) for
changelog management.

<!-- towncrier release notes start -->

## [0.3.0](https://github.com/theochemui/gpr_optim/tree/0.3.0) - 2026-07-24

Baker-24 reaches **24/24 barriers on reference on both CPU and CUDA** under the
classic Cartesian joint [E,F] GP-OIE stack.

### Added

- Certificate-driven band refinement (`gpr::neb::runOCINEBRefined`, CLI
  `--band-refinements` / `--band-certificate-force-scale` /
  `--first-attempt-wall-seconds`, `GPNEBConfig` fields of the same names). The
  climbing-image criterion certifies the climbing image alone, so a band
  kinked at the ridge can settle on a first-order saddle that is not the one on
  the minimum energy path. After convergence the CI-adjacent perpendicular true
  force is checked against a measured tier (`detail::bandPathCertificateHolds`,
  1.0 eV/A default); a band that fails it is under-resolved and is searched
  again at double the image count. The tier is calibrated, not tuned: across 47
  converged Baker bands it separates every on-reference saddle (worst CI
  neighbour <= 0.775 eV/A) from every off-minimum-energy-path one (>= 1.7),
  with zero mismatches. This closes 03_h2co (was 3.391, the wrong saddle -> 3.145)
  and 17_claisen (never converged at 8 images -> 0.646 at 16). The Python
  bindings and the `gprn` CLI share the library function, so both get it; the
  `production_baker_gpneb_config()` helper enables the board's 1-pass, 180 s
  defaults.

### Fixed

- Off-band rejected proposals are no longer swept by the force-residual
  thrash-clear: it read the band geometry and could not see that an adjacent-MEP
  trial requests a different, never-measured position, which livelocked the
  whole recovery (994 of 1000 outers doing nothing) and made
  `--climbing-image-converged-only false` unusable.
- Leave-one-out objective groups by geometry, not derivative channel: `x_ind`
  tags the channel (0 = energy, 1..D = gradient component), and the targets are
  laid out channel-major, so grouping on it held out a whole channel and left
  the other channels at the held-out geometry in the training set -- the same
  pinning the grouping exists to remove.
- Lengthscale-derivative sign in `calculateGradOfCovMatrix`: `dK/dlog(l) = +K * r^2/l^2`
  (the energy block carried the negated value, verified against 60-digit FD evaluation to
  8 digits on both hyperparameter dimensions).
- Observation pruning removed from the dimer: the drop-by-gradient-magnitude policy
  discarded 596 of ~600 oracle corrections on the Sella doublet cell, locking the training
  set at 8-10 rows while the true force grew from 6.1 to 13.7 eV/A (refutation livelock).
  The `InputParameters` fields stay parsed for file compatibility; the C API field is
  accepted and silently ignored.
- Fixed-EMD trust certificate as the default in both binaries: adaptive trust broke 98 of
  101 inner relaxations on the Baker 01_hcn probe (112 oracle calls vs 29 with the
  calibrated fixed-EMD radius at the same 1 meV barrier accuracy).
- Deficit-directed climbing-image oracle priority in GP-NEB: compares scale-free deficits
  (measured value over threshold) and serves the binding one; the event-driven rule it
  replaces starved the CI and drove 01_hcn to the 200-outer cap.
- Curvature closed-form: uses the Cholesky factor, not the Q-form. Theta-stamped validity
  on the HS-SVD objective state.
- Double y-scale in the HS-SVD predict paths removed.
- Python bindings fail fast on stale compiled extensions; attribute access raises
  `AttributeError` and an unknown acquisition label raises `ValueError` with the accepted
  set, instead of silently dropping configuration.
- `assembleExactHessian` clears `hssvd_objective_basis_valid_` on exit so every fit
  pays the same objective build and the SVGD per-call wall stays flat.

### Added (evaluated during 0.3.0 development)

- Evaluated and reverted: a symmetric data-anchored lengthscale prior (faithful-band location anchor) cost 48 vs 29 oracle calls on the HCN probe; the one-sided lengthscale floor remains the open design.
- Evaluated and reverted: uncertainty-aware oblique projection (--ua-projection) and whitened-fingerprint band relaxation (FingerprintBand, --band-space) -- both measured against the fixed-EMD certificate on the Baker probes and rejected; source files removed.
- Resolution-limit admission gate for the dimer: the effective EMD deduplication
  threshold takes the larger of the geometric stencil bound and the information floor
  `d_min = l_min * sqrt(sigma2/magnSigma2) / 2` (model-problem resolution law verified
  over six decades of noise).
- IRA endpoint pre-assignment for gprn (`--endpoint-assign`, default true): maps the
  product .con onto the reactant frame (permutation + rotation + translation via libira)
  before chain interpolation. Mid-run realignment hook (`--midrun-realign`, default off).
  The per-pairtype inverse-distance descriptor is invariant under these rigid-motion +
  same-element-permutation operations.
- Evaluated and reverted: scale-free adaptive trust radius from chain EMD spacing (threshold multiples anchored to the legacy growth shape, c_min=0.3, c_delta=0.7 of the median adjacent-image EMD) -- reverted to the fixed-EMD certificate default.
- IRA vendored as a wrap subproject (cmake, built at configure time); with_ira defaults
  true inside the with_tests block that builds gprn.
- `readcon` cell-matrix helper exposed; warning on dropped .con sections.

### Changed

- BLAS defaults to one thread per rank in gprd and gprn: multithreaded OpenBLAS spent
  ~95% of CPU in spin barriers on small dense operations (113 s -> 8.5 s on a ten-atom
  Sella dimer cell with one BLAS thread); MPI ranks own the parallelism.
- Dual-route HS-SVD stable-basis eigendecomposition on by default in both CLI binaries
  and as the library member default (`hssvd_dual_lapack_rrr_ = true`): operates on the
  nobs x nobs kernel instead of the full N x N primal (30% of the converged np=1 NEB
  wall on Baker 01_hcn).
- Chop tolerance defaults to 1e-6: the fixture kernel carries 99.9% of its energy in
  rank 40 of 215; trajectories stay bit-identical while the per-fit eigendecomposition
  costs ~10% less wall.
- Relative inner variance halt off by default: it broke 112 of 136 inner relaxations on
  the hardest Baker cell, which converges at 245 calls without it.

### Performance

- SLATE backend: rank-count-invariant trajectory at 24/28/13 (evals/accurate calls/outer
  iterations) across np=1..16, endpoint -7.18349 eV, matching the ScaLAPACK record saddle.
- d016 record 24/28/13 on the corrected lengthscale gradient: one trajectory across
  np=1..16, identical on ScaLAPACK and SLATE; the gradient fix removed the acquisition
  sensitivity that split trajectories by backend rounding and BLACS grid shape.
- 74/74 test suites pass on both ScaLAPACK and SLATE backends.
- HS-SVD kernel block reuse for full-obs subsets: skips redundant dist_at and per-pair
  derivative builds when a rank owns the entire observation set; bit-identical.


## [0.2.0](https://github.com/theochemui/gpr_optim/tree/0.2.0) - 2026-03-17

### Removed

- Remove legacy CMakeLists.txt, Makefile, and .gitlab-ci.yml; Meson is now the sole build system

### Added

- Add Coq formal proofs for SE kernel properties (symmetry, non-negativity, value bounds)
- Add `gpr::linalg` backend abstraction layer with Eigen, Kokkos, cuSOLVER, and stdpar backends selectable via `-Dlinalg_backend=`
- Add optional Google Highway SIMD acceleration for distance kernel hot path (1.4-1.7x speedup with frozen atoms)
- Enable nanobind stable ABI (limited_api=3.12) producing version-independent abi3 wheels for Python 3.12+
- Expose `GaussianProcessRegression` to Python with `default_gpr_parameters()` for standalone GP training and prediction
- Implement the earth mover's distance
- Remove overall rotations
- Use Capn'Proto for the parameters

### Developer

- Add Google Benchmark micro-benchmarks for dist_at() and SexpatCF covariance construction
- Add SymPy symbolic validation tests for GP kernel math and end-to-end nanobind pipeline

### Changed

- Bump minimum Python to 3.12; drop 3.9/3.10/3.11 support
- Convert owning raw pointers to std::unique_ptr in GaussianProcessRegression and AtomicDimer
- Replace standalone doxyYoda Doxygen site with integrated Sphinx/Shibuya documentation using doxyrest for C++ API reference
- Vectorize Eigen operations, pre-compute loop-invariant quantities, reduce heap allocations, and use block copies across the GP hot-path (Distance, Gradient, ADAM, ConstantCF, LikGaussian, GaussianProcessRegression). Benchmarks show 25% faster SCG dimer and 23% faster ADAM dimer vs main.


## Era: Laplace Approximation, ScaLAPACK, and EESSI - 2026-04

Work preserved under `archive/laplace-approximation-pre-rebuild`. This era extended the
GP backend with a full Laplace approximation for non-Gaussian likelihoods (R&W Algorithm
3.1, Newton mode finder, marginal log-likelihood eq 3.32), landed the first working
ScaLAPACK distributed-Cholesky path for the evaluateGradient trace-product (unblocking
MPI-distributed dimer runs at np>=1), and shipped an in-tree EESSI overlay for HPC
deployments. Key additions:

### Added

- Full Laplace marginal log-likelihood with opt-in non-Gaussian likelihood interface
  (`ObservationLikelihood`, `findFMode`, `laplaceMarginalLogLik`).
- `assembleExactHessian` for MAP-LBFGS optimization with exact Hessian-vector products.
- `gpr::linalg::trace_cholesky_solve` required by the distributed gradient path.
- Per-grid-point TP/GP hyperparameter configuration.
- Optional variance-weighted image acquisition in GP-NEB.
- SCG theta-shift skip predicate for reduced optimization overhead.
- In-tree EESSI software environment overlay with workflow documentation.
- Plotnine SCG curvature visualization.
- ScopedHeap / HeapVector arena allocator; mimalloc integration.
- TLA+ formal verification scaffolding for the SCG convergence protocol.
- Space-filling curve utilities; parallel SexpatCF covariance construction.

### Fixed

- ScaLAPACK `evaluateGradient` path: solve-based alpha and trace-product replace empty
  `invC` materialization that caused an Eigen Product.h:96 dimension-mismatch assertion
  at np=1 on the hardcoded CuH2 workload.
- Raw-theta Kff construction under the Laplace path.


## Era: GP-NEB, EMD Trust Metric, and eOn/CuH2 Port - 2026-03 (pre-0.2.0)

Work in `archive/dbcsr-precision-matrix-2026-03-26` and the common ancestor with the
Laplace archive. This era ported the GPstuff MATLAB reference into a C++/Python library
targeting the eOn .con I/O format, landed the GP-NEB orchestration loop and one-image-
evaluated (OIE) acquisition strategies published in ChemPhysChem (doi:10.1002/cphc.202500730),
introduced the earth mover's distance as the trust metric (replacing the Koistinen 2017
max_1d_log), and explored distributed sparse backends. Key additions:

### Added

- GP-NEB orchestration loop: AIE and OIE modes; climbing-image activation; IDPP and
  collective-variable initialization; spring-constant and convergence configuration.
- OIE acquisition strategies: MaxVariance, MaxForce, UCB, Thompson sampling;
  `perpendicularSigma` for variance orthogonal to the path tangent; triplet evaluation.
- Earth mover's distance (EMD) trust metric.
- LEPS analytical potential and Python binding.
- GP-accelerated minimizer (GPMinimizer), random Fourier features (RFF).
- ARD grid search for automatic relevance determination.
- Student-T process regression subclass with factorized likelihood and Bayesian model
  averaging (BMA).
- Convergence and saddle-point formal specifications in Lean 4 + Mathlib4.
- Fortran interoperability via comprehensive C API; Fortran tutorial documentation.
- DBCSR sparse backend benchmarks (29-552x throughput range over dense; architecture
  archived; superseded by ScaLAPACK/SLATE for the dense GP kernel).
- Precision matrix spectral path for TP; catlearn comparison reference benchmarks.
- Diataxis-structured documentation framework.
