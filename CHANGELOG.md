# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project uses [towncrier](https://towncrier.readthedocs.io/) for
changelog management.

<!-- towncrier release notes start -->

## 2.3.0 - 2027-01-01

### Removed

- Breaking change of the experimental quantum-path headers. The line-integral band, the open arc, the family rate, the spectral factors and the frozen-midpoint action leave `gpr/quantum`. Each one now has a successor in the Rust crate rginstanton. The how-to "Where the instanton units went" lists the old name and the new name. The C interface of that crate exposes the fixed-energy solve as `rginstanton_lineb_solve`. The other successors are Rust functions. The Gaussian-process algebra stays in gpridge. Recorded measurements in `bench/quantum/evidence` stay where they are.

### Added

- Add automatic redundant-internal Sella P-RFO stepping with analytic Gaussian Process Hessian-vector products (`--use-sella-internal` on `gprd`, `DimerParams.useSellaInternal`, and `GPDimer(..., use_sella_internal=True)`) and add block-Lanczos saddle-index certification (`--vibrational-stencil lanczos` across `gprn`, `gprd`, TOML, Cap'n Proto, C API, and Python bindings).
- Wire `rgsaddle` ABI 2.88 batched block-Lanczos saddle-index certification (`rgsaddle_saddle_index_with_modes_batched` and `rgsaddle_minmode_hvp_batch_fn`) across `gprn` and `gprd`. Multi-vector finite-difference probes (`x +/- h v_k`) and batched analytic HVP actions dispatch in single batched calls through `NEBBatchOracle`, `NEBHvpBatchOracle`, and `PotentialWrapper::forceBatch`, including packed frozen-atom bands in `gprn`. Expose `rgsaddle_sella_saddle_create_auto_internal_frozen` on `RgsaddleClient` and `RgSellaSaddle`.
- Wire analytic `rgpot_engine_hvp` callbacks through `PotentialWrapper` and `EnginePotential::wrap` into `gprn` and `gprd` Lanczos vibrational certification and dimer mode curvature refinement.
- Route `gprd --force-stop-certificate true --vibrational-stencil lanczos` directly through `measureLanczosIndex` (seeded with the dimer orientation and frozen-atom aware) instead of falling back to 3N-6 vibrational finite differences, constructing a symmetric Ritz Hessian for higher-order escape and emitting a consistent `oracle-stencil.json` report.
- Wire `rgdesc` SOAP and ACE (`nu = 3`) descriptors into `RgdescEnvironmentDescriptor`, in-process C++ environment-label assignment (`--gp-environment-types knn|soap|ace|knn+soap|knn+ace|rgdesc:<spec>` in `gprn` and `gprd`), and selectable SOAP/ACE active environment residuals (`--gp-environment-residual-descriptor soap|ace`).
- Wire `rgsafemath` certified incremental Cholesky bordering (`SpdFactor::border`, compensated `Dot2` triangular solves, and exact Schur residuals) into GP incremental conditioning and `LocalCartesianGP`, and add certified greedy MAP-DPP observation diversity selection (`GaussianProcessRegression::selectDppObservationRows`, `ActiveLearningSession::boundActiveSetToBandDpp`, `AtomicDimer::boundObservationsToTrajectory`, and `gpr::policy::DppDiversityPolicy`).
- `gpr::safemath` wraps `rgsafemath`'s noise-floor proof (`provesNoiseFloor`), compensated SPD residuals (`compensatedSpdResidual`), adaptive correctly-rounded SPD query ledger (`roundedSpdQueries`, `roundedSpdQueriesDiag`), and sharp signed dual-residual query certification (`certifySpdQueriesDual`). `GaussianProcessRegression::tryPredictCertifiedPotential` and `canCertifyPosteriorMeanPrediction` expose certified nearest-even binary64 energy and gradient mean predictions on dense MAP Cholesky models with verified scalar or heteroscedastic noise floors.
- Pass the last measured row of each IRC branch to `assess_traced_irc` as an `Observation`. Relaxation reuses the energy and gradient only at identical coordinates; minimum checks still run on both ends.
- `gprd --preset otgpd` follows the published OTGPD method, with rotation, translation and the SCG fit on rgmin, so trajectories and force-call counts can differ from the original code.
- C ABI 2.1 reports a hyperparameter fit that kept its length scales (`gpr_model_fit_kept`), builds a potential from a registry name and parameter text (`gpr_potential_from_name`, `gpr_minimize_potential`), restarts a band from an archive, names the rgmin method, and sets the kernel-tile threads. `gprn --version` and `gprd --version` print the library version, the commit when the build recorded one, and the linked libraries. The hyperparameter modes `GPR_HOPT_MAP_LBFGS`, `GPR_HOPT_RGMIN_SCG` and `GPR_HOPT_RGMIN_OPT` follow the modes already in the header.
- Both drivers accept `--gp-prior-mean-potential NAME[:PARAMETERS]`. The Gaussian process fits the residual energy and gradient and adds the rgpot mean back at prediction. The drivers count the check against the oracle and report prior evaluations separately. ABI 2.1 adds `gpr_set_prior_mean_potential` and `gpr_model_set_prior_mean_potential`.
- The drivers write a `.resolved.toml` record beside their results. It contains the command, resolved options, build versions, input file hashes and the reported total of oracle calls. Use `--params FILE` to repeat a trusted command. The driver checks the recorded input hashes and resolved values before it starts a search.

### Developer

- The Anneal test summary names every failed harness, including individual slow library tests, so the last lines of a Meson log identify the failing command.
- Measure certified host Gram products against serial exact sums and check every output bit across worker budgets.
- The metadata and installed library checks share the same wheel. The installation test checks that the embedded inventory covers the SciMap libraries used by the extension.
- The band-force parity test compares `NEBPath` with `rgsaddle_band_project`. The classical spring, the energy-weighted spring at an interior peak and a fixed-atom mask agree when the mean force is kept. A periodic chord slide and an endpoint energy maximum do not, so those paths stay local.
- The crate release job reads the project version with the same parser as the package checks. It refuses a mismatch with the Rust manifest before publication.
- The band comparison checks every rectangular process grid for one, two and four ranks. rgsafemath supplies the same trigonometric and exponential inputs to the synthetic tests across toolchains.
- Rank tests compare the local GP observation windows, measured calls, energies, gradients and coordinates on one, two, four and eight ranks. A separate check refits the initial kernel and rebuilds the final window from the retained rows.
- The Fortran reference lists the new potential, restart and fit routines. The driver references include the version report and the resolved parameter options.
- GPRidge uses the rotation and translation from one `rgdesc` fit for the oracle coordinates and the force transformation. All builds require `rgdesc` 0.6 or newer. The `use_rgdesc` option selects its descriptor kernels.
- A search shares its force-stop stencil with later stages through its active learning session. The empty process-wide reset function and its calls in tests have been removed.

### Changed

- The build uses `rgsafemath` `v0.27.1` (`1d4d452aec3c7cf7df5d8132d879a32223a6d256`, Meson floor `>=0.27.1`), `rgmin` `v2.6.0` (`7ef5c1fa462c8c037051074c7396bed746dd48bb`), `anneal` `v0.19.0` (`729157e40b7ad6e038c515bd88f4f1b0ada8fa69`), `rgpot` `v4.3.0` (`46dc0112061cfe9ac0b6767f6897f58b38c86557`), `rgsaddle` `v4.2.0` (`373462547d41b55bdd25fa1864f1e9756482f9bf`), `rgdesc` `v0.6.0` (`417be2ad461f036637055591d3aacc5ebb11af60`), `rgconf` `v0.10.0` (`49a84f4851fac8435ed0235332995f4d12aa6ad9`), `linkcell` `v0.9.0` (`e2afe9f356c2feef6e69c22c6829adf5bb1a3962`), and `minimage` `v0.3.6` (`13391b6e3e3956ccf3fcbb13e60c73eac008faed`).
- Use Anneal 0.19 or later for certified elementary functions and shared rgpot pair kernels for Morse energies and derivatives. A system installation supplies the library and headers directly.
- Bayesian quadrature, spectral elements and quantum fluctuations use rgmin's Gauss and Lobatto rules. The two element solvers share one differentiation matrix. GPRidge requires rgmin C ABI 1.86 or newer within major 1.
- Copies of a local band model now use the same rgsafemath factor for predictions. Conditioning no longer exports a dense triangular copy at each step.
- Both search drivers use the same posterior variance calculation. The GP retains small positive variances and checks the sign of each diagonal before reporting uncertainty. Remove `--stable-posterior-variance` and the `stable_posterior_variance` TOML key from input files. The wire schema reserves the field number.
- Small Bayesian quadrature factors stay on each MPI process. A solve reuses the node's local Cholesky factor without communicating the dense matrix for every right-hand side.
- gprn uses rgdesc to pair atoms within species. A slab wraps only along its periodic lattice vectors. The same bond graph check protects the input reaction for molecules and periodic systems.
- Seed `certifyForceStoppedNeb` block-Lanczos certification with the climbing-image band tangent (and lowest negative GP surrogate Hessian mode when available) instead of starting from an unseeded Krylov direction.
- GPRidge and the training product libraries use the installed `rgsafemath` ABI. Host Gram products reuse packed rows across tile workers, write the same correctly rounded result to both triangles, and avoid a second worker dispatch when a small Gram matrix fits in a short row copy.
- GPRidge uses `readcon-core` 0.27.4 so CON checkpoints can retain distinct isotope masses for atoms of the same element.
- Build only the oracle groups owned by the calling MPI rank; small batches share one MPI transfer and large batches exchange energy and gradient arrays in place.
- The UMA package command uses `rgpot`'s archive reader, streaming weights to a temporary file and replacing the working copy only when the wrapper requests an executable stack.
- In `gprd` and `gprn`, `--hyperparameter-mode rgmin:<method>` accepts the rgmin aliases of the methods it already accepted (such as `sd` and `pr`), ignores case, and treats hyphens, spaces and `_` alike.
- Release workflows verify uploaded PyPI digests, publish signed GitHub Releases with CycloneDX bills of materials and provenance attestations, add crates.io Trusted Publishing for `gpridge-sys` (`.github/workflows/publish.yml`), and scope CI push triggers to integration and release refs.

### Fixed

- UMA and metatomic builds keep static OpenBLAS symbols local while ScaLAPACK and IRA use private aliases for their imports, so loading GPRidge before a model runtime no longer changes which BLAS computes model forces.
- Promote `libgpridge.so` via `RTLD_NOLOAD | RTLD_GLOBAL` inside `ScalapackLib` when an `RTLD_LOCAL` host (such as Python `_core` or `ctypes.CDLL` on `libgpr_engine.so`) loads an adjacent stripped `libscalapack.so`, so private `gpridge_blas_*` imports and linked `libmpi` resolve cleanly without aborting.
- The build SBOM records the `rgconf` shared library used by the parameter reader, and a native test checks its bytes and `rgdesc` against their lockfiles and the build manifest.
- Keep the sign of zero in distributed covariance tiles, curvature samples, rank-local probes, and owned Cholesky entries / particle gradients across MPI ranks; share values in bounded panels and stop the fit on every rank when a particle gradient is malformed.
- Bayesian quadrature uses the shared `rgsafemath` error functions for Gaussian integrals, preserving subnormal tails and removing the local polynomial evaluator.
- Laplace integration and Stein particles map each hyperparameter point directly from one scratch coordinate and reject overflowing corner counts.
- Limit stack space for certified `rgsafemath` products on worker threads and use portable rounding checks in GP kernels.
- The ASE calculator reports why `rgpot` refused a geometry, counts the attempt, and clears the preceding energy and forces.
- Include the same `readcon` reader, Chemfiles support, and endpoint database in the CPU and GPU MPI environments as in the Python tests.
- Updated the documented `rgpot_engine_abi_stamp` minor version to `1.14` (layout `1`) to match the pinned `rgpot` wrap, fixing the ASE/eOn documentation example test and restoring documentation deployment.
- Pinned the TLA+ formal workflow to `v1.7.4` and scoped conda library paths in `test_cpmd_rgpot_host_loader` to the test executable only.
- Serial and distributed GP fits preserve small energy differences and observation noise when a large constant prior is present. Distributed fits reuse complete tiles of the existing factor when appending rows.
- The HS-SVD energy gate and joint prediction check cancelled variances against the bordered factor after replacing measured channels. An unresolved variance stays infinite and cannot pass the gate.
- The type stub of `gpridge._core` names `AtomsConfiguration` in `minimize_potential`, lists `AtomicDimer.preserve_seed_kernel` and documents `NamedPotential`. A test compares the public names of the stub with the compiled module.
- The covariance diagnostic gathers the active model's distributed factor. The append check can now compute the condition number and log determinant on more than one MPI rank.
- Use energy differences in the posterior mean and variance when the constant covariance obscures the signal. The first measured energy supplies the origin. Its noise enters the conditional variance once.
- A fresh GP dimer in OCI-NEB uses the band's optimizer, objective, priors and posterior limits. A dimer that borrows the fitted band model keeps its existing observations and fitted parameters.
- The HS-SVD posterior assigns zero latent covariance to a noiseless observation at its measured coordinates. Joint and mixed covariance blocks use the same regularized inverse.
- All ranks start the Lanczos saddle check with the same direction, even when adjacent images coincide on a worker.
- The Lanczos index check rejects saddles with an unresolved second mode. It uses the same two resolution limits as the full stencil and counts only physical modes.
- A local band refreshes its predictions from the entire measured batch before checking forces or returning a stopped path. An image keeps an oracle result only at the coordinates that produced it.
- A local GP uses the same derivative covariance blocks when adding data to a factor and when building the whole matrix. Predictions no longer depend on whether a copy of the model shares the old factor.
- The local GP uses rgsafemath to retain small derivative contributions when large forces cancel. Its likelihood uses the signal diagonal directly, and its history and live window measure separation with the same sum.
- For nearly coincident observations the local GP can lose the sign of a conditional variance. It checks the joint covariance and uses rgsafemath to form the Gram matrix of the prediction errors. An inconsistent prior still fails the check.
- Local GP likelihoods use the same signal variance and length as predictions. A fit with zero iterations preserves both parameters. The accepted fit reuses its factor and solved weights.
- Near a measured derivative the local HS-SVD posterior can have finite variances and an indefinite covariance. GPRidge checks the joint kernel and recomputes the prediction error covariance before returning it.
- The local GP uses the supplied signal variance and length scale for the first likelihood and its gradient. It reuses that factor when a line search returns to the starting point.
- Local HS-SVD covariances match each observed energy and force to its row in the selected training set. The variance and the mixed covariance use the same local inverse.
- Named potentials reject repeated keys, unknown settings and truncated numbers before loading a model. Double quotes preserve spaces and commas in a parameter value.
- The full and reduced saddle checks retain rotations in a fixed periodic cell. They use the same physical modes as block Lanczos. An all-moving mask removes the same rigid motions as an omitted mask.
- Both drivers preserve the requested local GP window sizes when applying a classic model profile. The fresh dimer inherits the band's windows before its first fit.
- Bayesian quadrature reports the model variance before leave-one-out calibration. Box and Gaussian integrals share rgsafemath accumulators that preserve the cancellation between the prior and the solved terms.
- Both drivers record the same GP settings with enough digits to reproduce small thresholds. The run records include the local fit schedule, pruning controls, residual descriptor and internal-coordinate selection.
- Posterior variances use the residual of a trial predictor to check a cancelling Cholesky pivot. A well-resolved query can pass even when another direction makes the full inverse bound unusable. Distributed factors reduce the same exact products across their owners.
- Atom matching uses the assignment solver in rgsafemath. It distinguishes nearby costs that the local tolerance treated as equal.
- Standalone UMA package preparation uses the same rgpot revision as the configured model loader.
- A rejected posterior variance reports its value, the prior signal and the relative error allowance. The exception keeps the full precision of each operand.
- Full-rank noiseless HS-SVD bases evaluate exact posterior variances, covariances, and prediction-error Gram matrices when all retained singular values are well-conditioned and no complement spectrum is discarded.

## 2.2.0 - 2026-12-30

### Developer

- Run the adaptive record-hold search and the ledger parity replay in the
  `anneal-slow` suite. Both run in the full test suite, once per build.
- The rgpot and rgconf wraps use the same potential and common schemas. The
  distribution check compares both files with the remote procedure call sources
  used by the engines.
- The build uses rgmin 2.3.3 and rgconf 0.10.0. The optimizer generates its
  reference pages when the manual builds. The configuration library and both
  rgpot interfaces use the same potential and common schemas.

### Changed

- Use the GPU for eligible host-resident triangular solves with at least 64
  rows and 6144 right-hand-side entries. The existing 64-column and 512-row
  cutoffs still apply. Factorization and resident solves retain their
  cutoffs.
- Pair-local covariance evaluation uses row-major feature storage, cached
  `PreparedAlphaK` state, single-lane contraction fast paths, and `TilePool`
  parallelization across `--linalg-threads` for assembly, trace contractions,
  and multi-query prediction while preserving scalar-Eigen floating-point
  reduction order.
- Bundled `rgsafemath` pins signed `v0.20.2`
  (`efe712f770d59911a5ef0425b3255df210f0788b`). The library exposes Layer-1
  certified enclosures, elementary and statistical kernels, dense symmetric
  positive definite, triangular solve, and Grassmann-Taksar-Heyman primitives,
  `rgsafemath_gram_filter_v1` certified Gram completion, and header-only
  `rgsafemath_exp_scalar` and `rgsafemath_exp_array` across `gpr::safemath`,
  `TrainingProduct`, `CertifiedVarianceGate`, and GP covariance kernels.
- The Python thread setter explains the per-rank worker budget and the single
  thread per dense product. The schema guide matches it.

### Fixed

- Static `libopenblas.a` builds now define `GPR_HAVE_OPENBLAS` for in-process
  Universal Models for Atoms and metatomic engines, so `configureLinalgThreads`
  clamps the hidden OpenBLAS worker pool to one thread instead of spinning
  against `libgomp`. The loader sets `GOMP_SPINCOUNT=0` and
  `OMP_WAIT_POLICY=PASSIVE` before loading engine plugins and clamps an
  engine's `RTLD_LOCAL` OpenBLAS pool when `libgomp` lacks passive waiting.
- Solves with cuSOLVER or a host factor can certify exact zeros beside
  non-dyadic results. The shared arithmetic checks the scaled equation
  against the original matrix before returning a result.
- Use the same rgsafemath exponential for the Morse and embedded atom
  potentials in rgpot 4.1.0. The package check verifies the Universal Models
  for Atoms archive reader and its stack flag handling against the pinned
  sources.
- Build linkcell and minimage from the revisions whose headers rgpot uses.
  The packaging check compares the headers byte for byte before installing
  either library.

## 2.1.0 - 2026-12-29

### Added

- The saddle validator exposes the force and signed curvatures behind each
  index report. An IRC launch can reuse the refined mass-weighted modes
  without measuring the stencil again.
- The three reaction path figures now open inside the manual with instructions
  for reading the energy surface. Each page offers the original offline viewer.

### Developer

- Build the band and dimer clients with the rgsaddle endpoint matcher and
  capped relaxation. Require rgsafemath 0.17.0 or later for certified dot products and
  verify independent solve rows and eigenpairs with the configured workers.
- The MPFR and mpmath prediction checks link the library used by the drivers.
  They exercise its executor and product implementation directly.
- The backend guide distinguishes the host factorization from parallel task scheduling and the separately built environment kernel.
- The collapsed-scale and LJ hop checks pin the rgsafemath contractions
  in the likelihood Hessian. The hop also compares the public evaluation
  count with the number of calls the potential receives.
- The distributed backend guide maps Cartesian observations to tiles and distinguishes the GP basis from direct distributed eigensolves.
- The independent frequency check accepts the measured Cartesian gradient
  differences for a branch end. It computes the mass-weighted sign resolution
  from the unsymmetrized columns and measures any extra mode probes.
- The prediction benchmark times columns of energy and force observations and compares every result with an exact sum of products.
- The stable basis, CPU dispatch check and high-precision benchmark use one
  host covariance solver with the same ordering and column signs. The benchmark
  reports the BLAS thread count as `eigen_blas_threads`.

### Changed

- An independent endpoint check can read the unsymmetrized Cartesian
  stencil in `assess_traced_irc`. A rejected end gets at most one tighter
  relaxation before rgsaddle matches the two final geometries.
- GPRidge requires rgmin C ABI 1.77 or later in major 1 and the C++ tensor
  handle. Meson checks the same declarations for bundled and installed
  libraries. A rejected curvature update leaves the reference point in
  place, while an identical BFGS pair advances it.
- GPRidge uses rgsafemath 0.18 to certify prediction products and round
  exact dots. The Ozaki kernels keep their reconstruction paths for
  products that need them.
- GPRidge uses the rgsaddle endpoint relaxer for deposited structures and both IRC ends. A traced path uses the shared relaxation budget. The returned energy and maximum force describe the accepted geometry even when the optimizer stops at the step limit.
- Prediction budgets workers by the number of scalar products in a block.
  A small number of long force columns can use the available workers without
  splitting a dot product across threads.
- Prediction distributes independent host columns through the local executor. Each energy or force component still uses one complete dot product. Device launches stay on the calling thread.
- The Baker driver takes the endpoint energy and geometry from the same
  accepted rgsaddle sample. It counts surface calls, including the initial
  mode estimate, and propagates exceptions raised in the energy callback.
  The native library requires rgsaddle 3.6.0 (ABI 2.85 or later in major 2)
  for accepted samples and the bounded IRC launch correction.
- The HS-SVD chain rule uses the same prediction contractions as the dense
  model. Independent images write their scaled descriptor Jacobians directly
  into the buffers consumed by the force calculation.
- The bundled rgsaddle can compute a bounded correction to the launch point of both IRC branches from the measured force and vibrational spectrum. The search result stays unchanged.
- The cuSOLVER backend uses the shared host kernels for small factors and
  narrow triangular solves. Dense benchmarks identify the path taken for
  each operation. Explicit device inverses still use cuSOLVER for the
  factor and every correction.
- The fit, dimer and internal coordinate solvers borrow their buffers through
  rgmin's C++ tensor handle. The rgmin subproject reports whether its build
  includes HiGHS, so GPRidge no longer patches the dependency.

### Fixed

- A failed SLATE eigensolve preserves the eigenvalue buffer for ScaLAPACK. Each driver gets a fresh copy of the input and runs at most once.
- All dense backends use the same rgsafemath inner product for Hessian traces.
  The GPU driver avoids two matrix transfers per trace. A distributed search
  computes the trace once and shares the rounded result across ranks.
- Concurrent callers of the tile pool keep their own pending operations.
  A busy pool leaves the second caller's work on that thread. Repeated joins
  on a completed operation cannot join another caller's work.
- Endpoint checks use rgsaddle's capped relaxation and reject incomplete
  force callbacks. The Anneal build preserves unchanged library outputs.
- Installing an endpoint observer that accepts both minima preserves
  the relaxation path and every oracle query in `assess_traced_irc`.
- OpenMP builds use the application's thread places for kernel loops and
  persistent tile workers, including when TBB is also linked. A bound primary
  thread no longer confines those workers to one core.
- Prediction reports device library, entry point and launch failures to its caller. A failed library load can be retried without restarting the process.
- Saddle validation restores the input coordinates when a force evaluation
  or descent fails. The calculator error reaches the caller unchanged.
- StdPar builds use the LAPACK declarations from the configured headers. The host covariance solver needs no Fortran `dsyevr` declaration.
- The Baker IRC benchmark requests the Gonzalez and Schlegel half-step pivot for GS2 and records the rgsaddle configuration and runtime versions with each result. A library with an incompatible configuration fails before the first surface call.
- The Baker IRC driver resolves librgsaddle and prints help in an isolated Python
  environment. It loads NumPy and the optional rgsaddle bindings when the
  calculation starts.
- The C++ reference separates the grid resolution check from the conversion
  of a Morton index to a Hilbert index. An example shows both indices for
  one point on a four by four by four grid.
- The Linux wheels build again when the vendored lock files name several `zstd-sys` releases that carry the same zstd. The build had stopped with "Expected one vendored zstd-sys crate, found 2". It still stops when the zstd versions differ, and names the crates.
  Because of this error, 2.0.0 and 2.0.1 are not on PyPI.
- The NEB callback count includes requested harmonic prefactor evaluations
  on the calling rank. The band and dimer counts keep their separate budgets.
- The RMSD plotting examples clear the caller's `PYTHONPATH` for the plotting command. This keeps NumPy extensions from the build interpreter out of the script environment.
- The StdPar backend checks factor and right-hand side dimensions before
  calling BLAS, and reports a failed LAPACK inverse. The local dense backends
  reject singular or nonfinite Cholesky pivots before computing an inverse or
  a log determinant.
- The StdPar backend shares the host factorization, solves and inverse
  with Eigen. TBB still schedules independent kernel blocks. This keeps
  OpenBLAS CPU dispatch from changing the covariance arithmetic.
- The dimer reports only calls made to the potential during an index check.
  A refused stencil costs zero calls. An invalid energy or gradient stops
  the check before the dimer can reuse that observation.
- The installed dense backends include their device selection rules without importing the private solver loader.
- The likelihood Hessian uses the same rgsafemath contractions for local and distributed probes. Small curvature terms survive cancellation between traces and quadratic forms.
- Update the rgpot engine C ABI stamp documentation and the `docs/orgmode/howto/ase_eon.org` ctypes verification example to match the pinned rgpot engine ABI 1.12 (layout revision 1).
- `gpr::linalg::orthonormalComplement` returns the zero-column complement before indexing trailing rows, avoiding undefined null-pointer arithmetic when the input already spans the space.
- `gpr::quantum::beadcorrection::harmonic` and `gpr::safemath::harmonicPhaseDeficit` are accurate to rounding for every mode and number of beads. The correction was the difference of two nearly equal logarithms, and above `u/(2N) = 0.01` the deficit was a difference too. A soft mode with `u = 1e-3` on 32 beads got a correction that was wrong by 3e-7 of its value, and with `u = 1e-6` it had no correct digit.
- gpridge configures again as a Meson subproject. It looked for its wraps below its own directory, replaced a `cargo` that the parent project had already looked up, and needed an rgpot with its own patches. The parent can also bring a minimage of headers only. An rgpot older than 3.8.0 now stops the configure step with its version. The SBOM describes a whole build, so a subproject writes none. A subproject no longer installs its `liblinkcell.so` and `libminimage.so` over those of a parent that has a linkcell or minimage of its own; the new option `rgpot_neighbour_libs` changes that.
- gpridge configures with the `libzstd-dev` package of Ubuntu 26.04. Its `libzstd.pc` names the directory that also holds a static library without position-independent code, and configure stopped there with `readcon-db` and `anneal` both on. The build now takes the shared library beside it.


## 2.0.1 - 2026-12-28

### Fixed

- Both drivers report the arithmetic and worker count once on rank zero. The band search and `gprn --dump-cli-args` share the same startup report.


## 2.0.0 - 2026-12-27

### Removed

- C ABI 2 removes `gpr_set_linalg_mode`, `gpr_linalg_mode` and `gpr_set_library_serial`. Rebuild native callers against the new library. Set `gpr_set_linalg_threads` before the first fit to share work across tiles and panels.
- Python uses one arithmetic policy for all worker counts. Use `set_linalg_threads(n)` to set the worker budget. The factorization selector and serial override are removed.
- The drivers and nudged elastic band (NEB) configuration use rgsafemath throughout. The `--linalg-mode` flag and `linalg.mode` key are removed. `--linalg-threads` sets the number of tile and panel workers per rank.

### Added

- Added a molecular surrogate that learns energies, gradients, and Hessians: `gpr_hgp_t` in the C API (C ABI 1.30), `gpr::HessianSurrogate` in C++, `gpridge.HessianSurrogate` in Python, and the Fortran, Rust, R, and Julia bindings. Its predicted Hessian interpolates between calculated second derivatives; `gpr_model_t` trains on energies and gradients alone.
- Both drivers report the total number of potential evaluations. The band
  driver identifies calls spent on diagnostics after the search. Search
  counts and the cost recorded with the final stencil remain separate.
- CusolverInverse now checks every solution component against the original
  symmetric matrix with rgsafemath. cuSOLVER reuses a resident factor for the
  solve and corrections. An inconclusive verification raises an error.
- Explore how a two-atom measurement supplies energy and gradient targets,
  then fit the same spring in a unit cube. The API guides give the array
  shapes, units and force signs for both tasks.
- Python's `assess_traced_irc` matches two measured intrinsic reaction coordinate (IRC) branches to relaxed reference structures. Its callback takes Cartesian coordinates and returns the energy and gradient.
- `assessTracedIrc` relaxes measured downhill path ends and both reference structures with rgmin on one potential. It reports the atom-labeled graph and distance checks, residual forces, and oracle calls without repeating a saddle search.

### Developer

- A single integer all-reduce synchronizes the training geometry and
  factorization status across ranks. Independent flags share one word.
  Rank-local evaluation bypasses the collective.
- Band pruning and training-set selection use the same ordered removal of a geometry, its energy and its gradients. Both energy vector orientations are accepted.
- Bayesian model averaging can reuse the training eigensystem for all
  noise levels at a fixed length scale. Covariance builders run on the
  calling thread in grid order so they can enter Message Passing Interface (MPI) collectives safely.
- Build and install the same Anneal C header without writing to its source
  directory. The C and C++ interfaces can include either library first.
- Build the band and dimer clients against rgsaddle 3.4.0 and the rgsafemath
  headers for exact sums and certified symmetric eigensystems.
  The minimum C interface for an installed rgsaddle library is ABI 2.82.
- Build the global and local optimizers with Anneal 0.16 and rgmin 2.2.2.
  Both use the same readcon-core release as the structure reader. Anneal
  uses the readcon-db 0.4 series for its archive. A fresh build can
  fetch the locked dependencies unless Cargo is configured to run offline.
- Check the StackHands environment on the allocated node and compare a device solve with a rational reference.
- Check the neighbor libraries in the build inventory against the linkcell and minimage
  lockfiles and the digests of the archives in the build tree.
- NEBPath copies consecutive image positions into preallocated matrices in
  either storage order. Checkpoints, restarts, GP fitting and the rgsaddle
  band solver use the same range and dimension checks.
- The C and Fortran GP-NEB checks require the same oracle counts on
  cuSOLVER, Eigen, Kokkos, and ScaLAPACK. A `gp_oie` run takes 13 calls, and
  an `ocineb` run takes 18 calls including the three calls in its dimer burst.
- The MPI benchmark bench_exact_reduction checks sums against serial digits before timing value, pair and triple reductions.
- The SciMap guide connects a force norm from the configuration format (TOML)
  to its stopping test and describes how the dimer and
  smooth overlap of atomic positions (SOAP) descriptor use the native libraries.
- The `bench_rgdesc` executable measures dense and sparse SOAP derivative
  construction for separated water molecules with fixed oxygen atoms.
- The dimer, NEB, endpoint and prefactor routines expand atomic masses in
  one place. A mass-weighted mode with inconsistent coordinates or invalid
  masses is rejected before Cartesian conversion.
- The optional `bench_featomic` executable runs the same water geometries as `bench_rgdesc`. Both support `--values` for exact comparisons of a given backend across builds, including frozen atoms, missing pairs and slab periodicity.
- The pullback chart delegates metric ownership, inner products and curvature
  diagnostics to rgdesc. Vector derivatives still write into Eigen buffers.
- The two band L-BFGS engines sample the same chronological history indices.
  They pass selected pairs directly to rgmin and compute the host direction
  only when the angle reset needs it.
- Use 69 signed words for a sum of binary64 values and 135 for a dot
  product. All ranks reuse a buffer of at most 4096 accumulators for a
  matrix reduction.
- Wall-clock and oracle budget stops use the same measured midpoint and
  orientation recovery. Both count completed force-stop certificate calls.
- `bench_distributed_gp --threads 1,4` compares the factor and solution hashes, log determinant and traces at two worker counts on a common MPI grid. A mismatch fails the benchmark.
- `bench_local_gp` measures local GP likelihoods, derivatives, conditional variances, predictions and conditioning with partial gradients. Use `--values` to compare fitted models and predictions between builds.

### Changed

- A collective selection of training rows factors the temporary covariance
  once across the process grid. Each rank receives the lower triangle for its
  observation blocks. The model keeps its training factor and cached transpose.
- Band influence and training-set pruning share the same factor checks and row scores. Independent geometries are distributed over ranks and workers. Batch removal stores only the selected columns of the precision matrix and the diagonal blocks needed to score the remaining rows.
- Distributed Cholesky solves, inverse products and incremental updates use the same tile order on every process grid. Inverse operations reuse the stored factor and avoid a full copy of it.
- Distributed gradient contractions use aligned tiles and a fixed reduction
  order. They match Software for Linear Algebra Targeting Exascale (SLATE) host
  operations across worker counts and process grids.
- Every backend now uses rgsafemath for numerical primitives and probability
  functions. Meson requires the library and installs its C++ headers with
  GPRidge when built from the wrap. The use_rgsafemath switch is removed.
- Exact MPI reductions reuse a buffer of at most 256 KiB per process. The panel length follows the number of digits in each sum.
- Full and appended GP bases share one status, eigenvalue, and eigenvector
  broadcast. Both split large matrices into chunks that fit the MPI count.
  The separate distributed eigensolver remains available through the backend.
  Environment variables leave the reduction order fixed.
- GPRidge takes SOAP derivatives from rgdesc's sparse environment blocks.
  The descriptor keeps frozen centers in the energy sum and only stores
  the moving coordinates that contribute to each force. The bundled rgdesc
  is 0.4.5. An installed rgdesc must be at least 0.4.1.
- Local GP conditioning reuses the Cholesky factor of the accepted likelihood when both covariance parameters match exactly. A rejected fit or a change on conversion from log parameters still recomputes the factor.
- Local GP fits evaluate value-only marginal likelihoods without forming an inverse. The solver reports the accepted fit's likelihood, even when it keeps the initial parameters.
- MPI sums of overlapping binary64 values use rgsafemath and round once.
  The build no longer accepts the deterministic_reductions switch.
- One MPI reduction carries finite digits, infinities, and NaNs for exact distributed traces and posterior sums. A single accumulator needs no heap allocation for the collective.
- One rank solves the dual kernel and projected basis on every process
  grid, including the one-rank case. Independent tiles share one arithmetic
  order. The process-wide factorization and serial kernel switches are removed.
- Reduce the leave-one-out objective with its gradient, and the predicted
  energies with their gradients. Each channel still rounds independently.
- Saved IRC traces and in-process roll-downs both use rgsaddle's labeled endpoint matcher. GPRidge still measures the force and curvature at the relaxed ends and counts each call to the potential.
- Share the equilibrated Cholesky, triangular solves, inverse and rgsafemath trace reduction between Eigen and host Kokkos. Each worker count uses the same panel order.
- The TOML reader registers a single setter per field and applies only values
  supplied by the user. It resolves aliases through rgconf and matches enum
  names to the Cap'n Proto schema. Canonical spellings such as gpAie and
  expectedImprovement work alongside gp_aie and ei.
- The band takes its energy-weighted spring constants from rgsaddle.
  Meson requires at least v3.1.0 so a maximum at either endpoint enters
  the taper. A mixed profile keeps uniform springs.
- The cuSOLVER adapter checks the rounding of each eigenvalue and each
  component of its unit vector with rgsafemath. An unresolved spectrum
  returns to the host solver without exposing partial results.
- The embedded-atom method (EAM) potential and the local Gaussian process use
  the same scalar exponential from rgsafemath. The rgpot and rgconf revisions
  share the potential schema. Source builds use the engine header supplied by rgpot.
- The local GP builds only the covariance row needed for energy variance. It reuses displacement storage across observation pairs and writes length-scale derivatives directly into the covariance derivative matrix.
- The molecular model average uses five training eigensystems for its
  25 models. Prediction and mean curvature share the same grid and
  reuse each length scale's noise-independent covariance blocks.
- The priors, band and endpoint checks use rgsaddle's Cordero radii. The IRC mass vector uses its standard atomic masses. These calls require rgsaddle ABI 2.82 or later in major 2.
- The source build requires Rust 1.91.1 or newer. The bundled readcon-core 0.27.3 and readcon-db 0.4.1 use the same frame specification. Wheel and source-distribution builds take their Rust version from `scripts/rust-version`.

### Fixed

- A band accepts row and column vectors of scalar energies and checks
  observation shapes and finite values before updating any image.
  Invalid endpoint dimensions and negative image counts raise an error.
- A build whose rgmin has no HiGHS (`-Drgmin:rgmin_features=capi`, or an installed one built with `--features capi`) is refused. Its L-BFGS fits could not keep the hyperparameters inside their bounds, so all of them failed and the search went on with parameters that were not fitted. Configure now stops, and a program that loads such an rgmin stops at its first call.
- A build with `CARGO_TARGET_DIR` set in the environment finds the `liblinkcell.so` that it makes for rgpot. It had stopped with `cargo did not write`.
- A rejected ASE measurement leaves both the training rows and the reference
  geometry unchanged. Observations, fixed-parameter appends and held-out
  calibration use the same checks for finite positions, energies and forces.
- A static gpridge that is to be installed (`-Ddefault_library=static` without `-Ddo_install=false`) stops at configure with the reason and the two ways out. It had stopped with a message of Meson about link_whole.
- An explicit convergence force norm now reaches the OCINEB dimer, rgsaddle
  band and minimum-mode searches, and the optional Sella refinements.
  Automatic selection keeps the molecular dimer's maximum atomic force test.
- Anneal and rgsafemath preserve the static archive on an unchanged rebuild. The build inventory generates the Anneal header, records the linked librgsaddle and omits optional crates that only appear in the lock file.
- Assign each NEB force-stop refinement and escape geometry to one MPI rank.
  Batched providers receive the same probes as scalar providers. A rejected
  step counts as an evaluation and leaves the last measured image in place.
- Band step limits keep finite atomic displacements measurable when their
  squares overflow or underflow. The fast inertial relaxation engine (FIRE) and
  L-BFGS preserve the direction of the full step. The rgsaddle and eOn adapters
  cap each atom independently.
- Bind parked Cholesky factors to the originating process group and grid generation. Two contexts with the same grid dimensions now reject each other's factors. A change in worker count preserves the factor.
- Both band optimizers use rgmin's L-BFGS pair store and curvature checks.
  A nonfinite block stays visible to the full-pair check. A length mismatch
  returns the fallback inverse scale without reading past either input.
- Both gprn and gprd accept the TOML reader's rgconf force-norm aliases when
  Cap'n Proto is enabled. An explicit auto preserves the file setting.
  An invalid norm causes gprn to report a command-line error.
- Bounded panels copy each owning rank's bits for covariance derivatives,
  manifold row contributions, and equilibration diagonals. The distributed
  covariance norm uses an exact sum of squares.
- Building the platinum Morse TOML test alone now supplies the LinkCell and
  MinImage libraries that rgpot opens when it evaluates the force. Programs
  that link libgpridge inherit these dependencies from the potential factory.
- Cartesian bands use rgsaddle for linear redistribution. Weighted, fixed,
  periodic, and inverse-distance bands retain their own geometry. All paths
  normalize spring rest lengths independently on each side of the fixed
  image, keeping the shorter side intact alongside large finite lengths.
- Cholesky column norms and Schur complements accumulate exact squares across ranks. A shifted or padded block-cyclic panel uses its own process grid, block sizes and leading dimension.
- Concurrent Bofill updates share an immutable rgsaddle ABI check.
  Broyden-Fletcher-Goldfarb-Shanno (BFGS), SR1, and Bofill use the same
  row-major buffer conversion and leave the Hessian unchanged on a refused
  or nonfinite update.
- Count the Lanczos launch and curvature checks in the first requested
  IRC branch. Both branches use scaled mass-weighted norms and reject
  non-finite surface samples, invalid directions and mode indices below one.
- Each exact accumulator retains the last subnormal bit across partitioned
  sums, inner products, and streamed merges, with or without compiled
  rgsafemath. Streaming products cancel accurately beyond the binary64 range.
  The same rgsafemath header supplies exact digits for distributed posteriors.
- Endpoint descent bounds each atom's step off a negative mode and requires a
  decrease in energy. Every deposited structure shares this relaxation with
  both branch ends. An independent IRC check polishes each point to at most
  0.001 eV/A before measuring frequencies, while keeping the search tolerance
  for endpoint matching.
- Endpoint matching and adaptive rotations use the same covalent radii as reactive atom typing. The endpoint graph now accounts for magnesium bonds in Grignard reactions.
- Exporting the README with Emacs 30 retains links to tracked Org files
  under `docs/orgmode`. The exporter handles ordinary Markdown links as before.
- Factorized Gaussian and Student-t likelihoods sum projected targets and weighted modes reproducibly. The shared arithmetic keeps small Student-t corrections and finite weighted squares at extreme exponents.
- Fix a crash on the first optimizer call from a Python extension linked
  against the shared library. The rgmin, rgpot, readcon-core and readcon-db
  checks cache the result of each library's compatibility check in one
  thread-safe initializer.
- GPRidge uses the signed rgsafemath 0.15.0 release for exact reductions,
  the covariance exponential and verification of device solves. The
  eigenpair check updates its exact residual once per correction.
- Host Cholesky backends and the distributed inverse use the same logarithm and exact sum for the log determinant. Cancellation between large and small Cholesky diagonal entries preserves changes close to one.
- Idle ranks report invalid inputs as argument errors when another member
  of their communicator rejects a Hessian product, covariance block or atomic
  fit. The error is shared before the next data transfer.
- Leave-one-out calibration keeps the log predictive density of rare
  observations, including repeats at the same site, using rgsafemath
  normal quantiles and Student-t normalization (0.13.0 or newer; builds
  with an older system library retain the local fallback).
- Linux builds stage the shared linkcell and minimage libraries selected by Meson next to rgpot. Both C headers must match rgpot's pins. An offline build no longer needs a second linkcell checkout or Cargo build.
- Local GP bands share rgsafemath's scalar exponential and logarithm for
  the covariance, log determinant and length-scale fit. One-bit differences
  in these functions could change which observations enter the finite history.
  The scalar header works with the compiled kernels enabled or disabled.
- Local GP fits use the shared `log1p` kernel to keep the duplicate distance accurate when the noise variance is small compared with the signal variance.
- Local GP prediction accepts the query vector as the gradient output, including when the model retains only a subset of the coordinates.
- NEB tangents and spring forces stay finite for large chords whose squared
  length overflows. Weighted springs and path redistribution use the same
  scaled length.
- Order-one dimer escapes validate Cartesian coordinates before fitting the
  surrogate and use the masses of the moving atoms. The duplicate threshold
  stays finite for large coordinates whose squared norm overflows.
- Path seeding clears stale energies, forces, and uncertainties on replaced
  images across linear, image-dependent pair potential (IDPP), and S-IDPP
  layouts. Python shares the rgsaddle seed adapter with C++, and each Python
  IDPP function returns the row-major result directly.
- Preserve the magnitude of opposing triple products below the range of a
  binary64 pair. These contributions can decide a rounding tie when different
  ranks hold the positive and negative terms.
- Random Fourier feature predictions share one feature matrix per geometry.
  Rank-local solvers batch its energy and gradient columns, with verified
  solutions on cuSOLVER. The covariance is symmetric and its diagonal uses
  the same exact dot products as the marginal variances.
- Reject invalid Hessian products before assembling a Nystrom sketch.
  A failed rebuild clears the old factors on every participating rank.
  Independent columns use the fitting group's collective assembly and
  share one product matrix per rank.
- Rejecting a new rgsaddle band, minimum-mode or Sella session preserves the
  active session and its positions. The session owns its native handle even
  when the client that created it goes out of scope.
- Resolve soft vibrational minima with measured curvature and a bound on the coupling to all other physical modes. Reports use JSON null when a comparison block is absent.
- Share the random stream between posterior sampling, Krylov probes,
  Hessian sketches and reaction paths. The largest uniform variate stays
  strictly below one. Hessian sketches retain their original seed and
  coordinate order.
- Source-distribution installs pass `--no-config` to `uv pip install`. Clean build environments keep `meson-python` instead of inheriting `no-build-isolation-package` from the checkout.
- The C example uses the configured linker flags with installed libraries
  and Python wheels so the linker can find the matching C++ runtime.
- The NEB and dimer stopping tests use scaled Euclidean norms for whole
  gradients and Cartesian triples. A finite force stays representable even when
  its square overflows or underflows binary64.
- The OpenMP scaling benchmark checks the measured worker and BLAS counts and
  compares repeated predictions bit for bit. It reports speedups only for
  successful runs with a paired single-worker reference.
- The ScaLAPACK EasyBuild recipe retains the module search paths when
  Open MPI selects new dynamic tags. The drivers and shared library now
  use the standard EasyBuild runtime library search path (RPATH) check.
- The TOML loader resolves band force norms through rgconf 0.6 or newer.
  It accepts the canonical names and historical aliases, preserves automatic
  selection, and rejects unsupported search norms. Both drivers
  use the same parser for the convergence force norm.
- The dimer and NEB checks classify a saddle using only the independent
  displacements the stencil measured. Reconstructed columns and frozen
  coordinates are excluded from negative modes. The dimer reuses the measured
  spectrum for its orientation vector, and complete anchored stencils avoid three
  dense matrix products.
- The dimer uses rgsaddle for rotational forces, trial angles and force
  reflection. Scaled norms preserve the trial angle at extreme force scales.
  An invalid torque prevents the measured mode from passing the rotation test.
  The linked rgsaddle library must provide ABI 2.75 or a later 2.x minor.
- The distributed GP benchmark escapes labels and product paths, reports the
  inverse trace in hexadecimal, and exits with an error on write failure.
  Cross-rank runs show identical factor, solve, and trace hashes across worker
  counts.
- The distributed benchmark uses the same exponential as the covariance
  kernels and records the seed and kernel parameters in every row. Points
  above 64 dimensions have independent coordinate counters. Invalid numbers
  and process grids produce an error before measurement.
- The distributed factor, inverse and triangular solves use one tile order.
  The thread budget applies to independent tiles, with one BLAS thread per
  product. Archived configuration names preserve their cache invalidation
  and use the same default tile size and worker count.
- The endpoint certificate bounds each atom's L-BFGS step by the smaller
  of 0.2 Å and the local reach. A steep polishing step can otherwise
  leave the basin reached by the downhill walk.
- The legacy dimer reader validates the binary layout and translates it through
  the shared Cap'n Proto reader before updating any runtime settings. Both
  readers reject nonregular binary inputs without waiting for a pipe writer.
- The rgsaddle band now uses the configured GP band spring, step limit, convergence tolerance and periodic cell. It excludes fixed atoms from the projected force and follows the outer search's climbing phase.
- The rgsaddle callbacks reject an invalid band before acquiring any image and return only complete, finite results. The fixed GP evaluates a whole band in one prediction. An active GP keeps the order of acquisitions.
- The rgsafemath norm and angle adapters accept matrices and strided views.
  Contiguous double inputs pass directly to the kernels when their orders
  agree. Mismatched matrix shapes return NaN for angles, and row norms reject
  overflowing buffer sizes.
- The thread guard restores the caller's Eigen and BLAS thread counts across
  endpoint checks and parallel local kernels on normal return and exceptions.
  Each overlapping scope keeps products single-threaded until the last active
  call finishes.
- Use the same Cholesky, solve and Gram panels with one worker and a worker pool. Reverse scheduling tests compare the complete output bit for bit.
- Vector gathers preserve signed zero, infinities and NaN payloads on both
  linear and rectangular process grids. They use the matrix column gather,
  which copies the owner's bits without floating-point addition.
- `GPRidge.jl` loads on Julia 1.13. It stopped with `TypeError: in ccall library name, expected Symbol`, because every call named the library through an expression, which Julia 1.13 no longer accepts.


## 1.6.1 - 2026-12-26

### Fixed

- A build on macOS completes when the prebuilt chemfiles archive cannot be downloaded. `chemfiles-sys` then compiles chemfiles from source, and the zlib inside it replaced `fdopen` by `NULL`, which the headers of current macOS SDKs reject. One failed request to GitHub was enough to stop a source install or a wheel build.
- The C reference says that `gpr_model_train_marginal_likelihood_checked` also fits the noise variance, and that it often ends with `GPR_ERR_OPTIMIZER` for data without noise.
- The walk that `gprd` makes after a complete stencil has refused a midpoint turns the fragments of a free molecule instead of pulling them along straight lines. Its model of the Hessian now also exists in bonds, angles and dihedrals, and the model whose prediction is nearer to the measured gradient proposes the next step. Before the closing stencil the walk follows the second mode of its completed model for a few gradients, so that a hidden negative mode does not cost a second refused stencil. In 48 repeated refinements of the Grignard and the oxirane case of the Birkholz-Schlegel set, from starts that differ by at most 1e-6 Angstrom, the mean falls from 502 to 275 oracle calls. Each of them takes fewer calls than with 1.6.0, and all 48 end at a certified saddle, one more than before.


## 1.6.0 - 2026-12-25

### Added

- `gpr_model_set_fit_rows` and `gpr_model_get_fit_rows` (C ABI 1.29) set how many rows the hyperparameter fit of a model uses: 0 for every row, 5 by default as before. The C++ wrapper and the Fortran, Julia, Python, R, and Rust bindings carry the setting. A fit on a subset depends on the order of the rows, a fit on every row does not; the manual describes how the subset is chosen and when to use every row.

### Developer

- A coverage build (`-Db_coverage=true`) counts the functions of this project only. The counters of Eigen's templates took more than half of the time of an unoptimized test run, although the report drops those files: one case of `test_free_energy_rate` takes 94 s instead of 236 s, and one of `test_free_energy_surrogate` 185 s instead of 464 s.
- The `Cargo.lock` of `gpridge-sys` is compared with the published RustSec advisories every week and whenever the crate changes. `rust/gpridge-sys/deny.toml` holds the policy: no advisory, no withdrawn release, only permissive licenses, and crates.io as the only source.
- The coverage job accepts line counts of more than 2^32 and negative ones. The matrix kernels reach the first over the whole suite. The second come from threads that count on the same line and lose increments. `gcovr` stopped at both, because it takes them for defects of `gcov`; it now counts a line with a negative count as not run.
- The coverage job compiles without debug information and starts one compiler per core. Six compilers at once held 14.3 GiB for the largest sources of the drivers, and GitHub's runner with 16 GB was lost during the build. No line changes between run and not run by this. The report leaves out 55 of its 142277 lines, each the first line of a statement that spans several.
- The engine loader tests give each Hessian-vector product an output of three coordinates per atom. With a single number behind it, the loader could see the next variable on the stack as an overlap of direction and output, and it refused the call in the thread sanitizer build.
- The fuzzers of the C API call sequence, the environment types, the seed kernel and the `.con` frames run in CI. The job built them with the others but never started them.
- The full sanitizer matrix runs as three hosted jobs: the suite under the address and undefined-behaviour sanitizers, the fuzzers, and the suite under the thread sanitizer. In one job they reached the six hours that a hosted job may take. `SANITIZER_PARTS` selects the parts of `scripts/run_sanitizer_matrix.sh`, and a run in which no suite and no fuzzer has run fails.
- The job that merges the C++ and the Python coverage accepts the report of `gcovr`. `lcov` guessed where each C++ function ends, counted the code behind a lambda as part of the lambda, and stopped. The merge no longer guesses. It also leaves out the checks that refuse a line of which only the part without branches ran, such as a `catch` whose exception never came.
- The test harnesses of the anneal subproject are compiled without debug information. On four cores their compilers held up to 7.8 GiB beside the C++ ones, and now 4.1 GiB. The files of the build take 5.2 GB instead of 52.5 GB. A panic still names its file and line.
- The tests of `gprd`, of the bordered variance and of the three NWChem stores use a directory of their own below `TMPDIR` and remove it (`tests/support/TemporaryDirectory.h`). The first two wrote fixed names to `/tmp`, so that two runs on one machine could read each other's files and a second user could not write them. The NWChem tests left their directory behind.
- The version check reads the number behind `Kernel Tuner` in the GPU guide as that program's version. A gpridge release with the same number passes the check.
- The weekly statistics workflow commits to `develop`. It no longer keeps a branch of its own or opens a pull request against `main`.

### Changed

- Bump the bundled `rgsafemath` wrap to `v0.11.0` (`eed51d94`). The largest measured errors of its elementary and special functions are 0.50 to 0.52 ULP, and they run 1.1 to 7.4 times as fast. `erfc` in the expected improvement, the Bayesian quadrature and the acquisition weights, `sinpi` and `cospi` in the spectral kernels, and the logarithms of the quantum rates return other last bits. `exp`, and with it the covariance kernels, keeps its bits.
- Bump the bundled wraps of `rgmin` to `v1.7.0` (`4a1bc661`), `rgdesc` to `v0.3.1` (`1b0e5c50`) and `rgsaddle` to `v2.1.0` (`c6a9f097`). The three use `rgsafemath-core` 0.10.1 (was 0.6.0), and their sums and dot products carry the rounding errors along. Fits, descriptor metrics and band steps can return other last bits. The C ABIs that GPRidge calls keep their major versions.
- GPRidge requires rgmin C ABI minor 68 or newer (was 43), which declares `rgmin_minimize_hvp_precond` and the value noise of `rgmin_control_t`. The bundled wrap meets it.
- The dense kernels of the default build take fewer cycles at the same bits. On one core of a Xeon Gold 6248R and a Xeon Platinum 8358, the previous release needs 1.0 to 1.5 times the cycles of this one for triangular solves, 1.05 to 1.7 times for products with eight or more columns, 2.0 to 2.4 times for full 64 x 64 tiles and 1.02 to 1.06 times for Cholesky factors of order 32 to 1024. Products with four columns and factors of order 16 gain nothing. On an EPYC 7713, which has no AVX-512, solves gain up to 1.35 times, these factors 1.03 to 1.08 times and tiles 1.06 times, large products nothing. Exact column norms run on all threads. Covariance and descriptor assembly reuse their buffers and exponentials, and distributed factors are transposed in batches that fit the memory of a rank. The angle between two vectors is summed without temporary arrays, so its last bits can change.
- The gate of `pot::ActiveGP` and `libgpr_engine` compares every force component with the noise of the model, not the energy alone. The process answers when the latent standard deviations of the energy and of every force component stay within `sigma_lo_factor` times the noise. Near a training row the energy is known to second order in the distance and the force to first order, so with the energy alone the process answered with forces it did not know: on relaxations of H2 on Cu(110) its largest force error was 0.375 eV/Angstrom, and it is 0.023 eV/Angstrom now. The oracle is called more often at equal settings; a larger `sigma_lo_factor` trades force error for calls. A batch call asks for the least known force when every energy is resolved.
- The internal-coordinate retraction of a system with more than 160 active coordinates runs on rgmin's trust-region Newton-CG driver. It no longer solves a full eigenproblem of the normal matrix in every Gauss-Newton step. Both searches end at the same least-squares point, so results of such systems change at the level of the convergence threshold. Systems of at most 160 active coordinates keep their bits.
- The vibrational probe of an endpoint solves no dense eigenproblem in every sixteenth Lanczos step while its projected Hessian is positive definite. A Cholesky factor that grows with the basis shows whether a negative mode can be certified, so a minimum with several hundred vibrational coordinates costs O(m^3) instead of O(m^4). Systems of at most 64 vibrational coordinates keep their bits.
- `pot::ActiveGP`, `libgpr_engine` with an empty configuration and `ActiveGPCalculator` learn every answer of the oracle. The bound of 20 times the noise withheld rows from a model that has few of them and is uncertain nearly everywhere: on relaxations of H2 on Cu(110) from strongly displaced starts the largest force error after 80 oracle calls was 67.7 eV/Angstrom with the bound and is 4.4 eV/Angstrom without it. `sigma_hi_factor` still sets a bound, compared with the energy alone. A configuration that carries the factor keeps its value; the `GprParams` message of rgpot carries 20 unless the host sets another one.

### Fixed

- A `gp_aie` or `gp_oie` search tightens the relaxation on its model with the force of the whole band as soon as every image is measured. Since 1.0.0 only the image planned for the next measurement had done that. An iteration that measured the complete band without a planned image left the tolerance as it was, so the next relaxation could end where it began, and the search measured the same places again until its iterations ran out.
- A `gprd` search with fixed atoms recovers from a stop on a midpoint with more than one unstable mode, as a search without them does. With `--force-stop-certificate` or `--oracle-stencil-output` the stencil handed its modes over in the coordinates of every atom, and the search works in those of the moving ones: the refinement along the soft modes and the escape refused them, and the run ended without a certified saddle.
- A band at rest climbs before the search may stop. Springs can hold a band at rest with no image at the saddle, for example a relaxed band that is given as the initial path. The `standard` and `gp_local` searches reported such a band as converged without letting an image climb.
- A band that does not converge no longer gives a wrong `stop_reason` in its C++ result. After a certificate had refused the geometry of its stop the reason still said `Converged`, and a band that stalled or returned an image above its force tolerance named the iteration budget with iterations left. The reason is now `IterationBudget` only when the band has no outer iteration left, and `Unspecified` otherwise. The result's `converged` was already false.
- A band with `--force-stop-certificate true` and no saddle stage behind it goes on when the stencil of its stop finds more than one unstable mode: the climbing image steps along the extra mode, and the band resumes. The search used to end there as refused.
- A band with `--force-stop-certificate true` or `--oracle-stencil` and no saddle stage behind it goes on when the stencil of its stop finds no unstable mode. The climbing image then rests in a minimum on top of the barrier: it moves to the maximum beside it, and the band resumes. A band that shows no higher point ends unconverged. The search used to report such a minimum as converged, with `Certified: unresolved` in the driver.
- A constant kernel whose variance is negative, NaN or infinite makes the model fail to condition again. Since 1.4.0 the factorization left such a term out and reported success, while the predictions still added it.
- A dimer axis with an infinite component publishes no image: `AtomicDimer::rotateDimer` keeps the caller's image, as it does for a NaN axis. It stored infinite coordinates and NaN forces, whose sign depended on the optimization level of the build.
- A dimer phase whose trial the potential could not evaluate no longer offers its image to the recovery of an OCI-NEB burst. Its record joined the last accepted midpoint to the curvature of the failed trial, so a midpoint without a negative curvature could count as one with it.
- A dimer search can no longer walk on its surrogate for ever. Where a second curvature of the surrogate passes through zero, the walk could cross that surface back and forth. Each of these steps was new and lowered the force by a rounding error, so no cycle check applied, and a search without an iteration limit, as an OCI-NEB burst is by default, did not return. After 128 steps, and after every further doubling, a walk whose second half led nowhere and found no lower force now ends, and its point is measured.
- A process that starts MPI without a launcher leaves no file behind. With the ScaLAPACK or SLATE backend and Open MPI 5, each such run of `gprn`, `gprd` or a program that calls the library left a shared segment in `/dev/shm` (`sm_segment.*`, 16 MiB, sparse), which only a launcher's daemon would have removed. So did every process of `srun --mpi=pmi2`, a launch that Open MPI 5 cannot join. Such a process has no peer, so MPI starts without the shared-memory transport now, and without `uct`, which opens the network devices: a short run on a node with InfiniBand takes 1.19 s instead of 1.48 s. A value of `OMPI_MCA_btl` set by the caller stays in force, and the programs that a run starts no longer inherit the choice of the run.
- A search finds a barrier that lies between its last image and the higher endpoint. Since 1.2.0 no image had climbed on such a band, which is common in strongly endothermic and exothermic reactions: the search stopped below the saddle and reported convergence, or used up its iterations. An image is now measured in the middle of the gap beside that endpoint, and again, until it lies above both endpoints and climbs. Images that have already slid into the well of the endpoint do not hide the barrier in front of them. This holds in every mode. Relax the endpoints to `--converged-force`, so that the search recognises them as minima.
- An OCI-NEB burst no longer climbs back along a direction it has just descended. At a point with two negative curvatures the dimer measured the second one and stepped down along it. The axis of the path then selected the mode of the next step, and that could be the descended direction itself. The burst went up again and measured the same places over and over, and some OCI-NEB searches did not return. A burst now ends as soon as the oracle measures a second negative curvature where one of its phases starts, and the band receives the best midpoint the burst has measured. The two curvature probes and a rescue step to a known place also no longer clear the count of probes that found nothing new, which ends a burst after three of them.
- Compiling `gprn` or `gprd` alone, as in `meson compile -C builddir gprn`, also builds the neighbour-search libraries that rgpot opens at run time. Since 1.1.0 such a driver stopped at its first `morse` energy with "the neighbour search needs the linkcell library and none could be used". A complete build and an installed driver always had both libraries.
- One image ends a search only when it stands on the barrier: above both endpoints, and not in the well of one of them. `gp_oie` and `gp_aie` could return a quiet image below the higher endpoint or in its well as the saddle, and `gp_local` could step over a barrier close to an endpoint and return the geometry of that endpoint.
- The `gp_local` search no longer alternates between geometries that it has measured. Its springs changed between equal and energy-weighted ones with the set of measured images, and an image that began to climb stayed where it was, so a short band could spend one call per iteration on two known places until `--max-iterations`. The springs of this mode are now equal, as in the other modes that relax on a surrogate, and `--spring-constant-min` has no effect in it. Its paths and call counts change.
- The `gp_oie` search measures the image that stops its relaxation. It used to measure the image that was uncertain before the relaxation instead, even when the model knew the force at the place to which the relaxation had moved it. A search could then repeat the same relaxation for about a hundred iterations, and spend each call on a place that it had measured already.
- The index certificate of a band or a dimer search with frozen atoms counts the modes of the moving atoms alone. With `--vibrational-stencil full` it also counted the curvatures of the frozen atoms, and in every mode it could leave out rigid motions of the moving atoms that the frozen ones hold. It could refuse a saddle of index one that way, or accept a point with a second negative mode.
- The model of `libgpr_engine` changes only at an incorporation boundary: a batch call or `rgpot_engine_hint`. After the first boundary every prediction took in the rows that waited for the next one, so energies, forces and `rgpot_engine_model_state` changed between two boundaries and `on_model_update` did not report the change to a host that keeps quasi-Newton history.
- The quadrature posterior of a model without mean basis functions carried an Eigen factor whose status had never been set, and copying it read that value. No result depended on it, but the read is undefined behaviour, and a sanitizer build of GCC stops there.
- The soft-mode walk that follows a refused saddle certificate in the dimer reads predicted energies relative to the last measured point. A rejected step that starts from a predicted point is judged again after that point has been measured.
- With the ScaLAPACK or SLATE backend and more than one rank, evaluations that belong to a single rank (Stein variational particles, Laplace grid points, slice samples, leave-one-out geometries) entered collective steps since 1.4.0, and MPI aborted or hung when the ranks had different numbers of them. Such an evaluation takes no collective step now.
- With the ScaLAPACK or SLATE backend and more than one rank, the random-feature model could not be conditioned since 1.4.0: the solve asked every rank for the right-hand side, which only rank 0 holds. The shape on rank 0 decides now, on every rank.
- `SpectralMaternPullbackKernel::optimizeHyperparameters` runs rgmin's L-BFGS. The optimizer it replaces reported `converged` with a gradient above the tolerance as soon as a step no longer changed the likelihood (since 1.3.0). `converged` now means that no gradient entry exceeds `grad_inf_tol`, or that the fit ended on a `relative_nlml_tol` the caller set.
- `bench/baselines/baker_irc_rg.py` follows reaction paths again. It stated major version 1 of the rgsaddle C ABI. The library opens no session for another major version than its own, which is 2 since the wrap of 1.2.0. With `--refine-ts` the script also passed a field that the configuration of the library does not have. The library read the limit of a step as nearly zero, and the saddle stayed where it was. `--self-test` covers the refinement now, and a Python test runs it with the library that `gpridge` loads.
- `fps_history = 0` in `gpr::InputParameters` and in the Python `gpr_params` fits the hyperparameters on every row. `GaussianProcessRegression::initialize` read the 0 as a row count, so the fit kept only the 2 latest rows.
- `gp_oie` and `gp_aie` read memory before the first force of the band when an iteration planned no image and climbing began in it.
- `gpr::io::initializeAtomsConfiguration` sizes the pair-type matrix by the largest type number in use. With gaps between the numbers it wrote past the matrix. `gpridge.initialize_atoms_config` raises `InvalidArgumentError` for a type number that is not below `n_atom_types`.
- `libgpr_engine` learns from its first incorporation boundary on. With the empty configuration or a gate configuration the model had no signal variance, no noise and no optimizer iterations, so after the first boundary it answered every geometry with the mean energy, zero force and variance 0. It now takes the noise, jitter and optimizer limits of `gprd` and seeds its first fit from the rows. The gate compares the latent standard deviation of the energy with the square root of likelihood variance plus jitter, both in the units of the energy, and a fit on a single row keeps its length scales and fits the amplitude.


## 1.5.5 - 2026-12-22

### Changed

- Upgrade documentation figures to `chemparseplot` 1.19 multi-panel plates (plan, 3D height relief, profile, relative variance contours, light/dark paired previews, print PDFs, and interactive HTML NEB viewers), host figure assets on Hugging Face (`HaoZeke/plot-docs`) pinned via `docs/figures.pin` and verified with `docs/fetch_figures.py` and `docs/check_links.py`, and remove legacy committed PNGs from `docs/orgmode/_static/`.


## 1.5.4 - 2026-12-21

### Changed

- Publish a thin PyPI source distribution (tracked sources, pinned wraps, wrap overlays, and build SBOM, excluding non-runtime figure/concept/run artifacts) while building wheels from a separate offline vendored source bundle whose Cargo cache is pruned to the compiled wheel target dependency graph (excluding dev-dependencies and non-C-ABI workspace members).


## 1.5.3 - 2026-12-21

### Fixed

- Allow Apple Clang `-Xpreprocessor -fopenmp` in staged `openblas.pc` checks, restrict the `libquadmath.dylib` check to `x86_64` macOS (where GCC ships `libquadmath`), and avoid `pipefail` `SIGPIPE` during `gfortran` binary discovery in `scripts/cibuildwheel_macos.sh`.
- Fall back to Apple Clang `-Xpreprocessor -fopenmp` plus `omp.h`/`libomp` compiler lookup in `meson.build` when Meson's built-in macOS OpenMP probe (which only inspects Homebrew's `libomp` prefix) does not find OpenMP.
- Pin `link_language: 'cpp'` on the Python `_core` extension module and C++ shared-library targets that link `rgpot`'s static Fortran kernels, and remove unversioned link-time `libc++` symlinks and static archives from the private macOS `x86_64` `conda-forge` staging prefix so Apple Clang always links `/usr/lib/libc++.1.dylib` rather than `@rpath/libc++.1.dylib`.
- Remove the gp-state temporary when a save fails.
- Retry the 0.4 chirped path-Hessian length when the final factor raises.
- Retry the 0.4 path-Hessian length when the final factor raises.
- Set `LIBOMP_PREFIX=$HOME/.local/macos-deps` in `[tool.cibuildwheel.macos]` `environment` (`pyproject.toml`) so `linkcell`'s build script resolves the staged `libomp` on both Apple Silicon and Intel macOS wheel runners.
- Stage `conda-forge` Cap'n Proto `.capnp` schema files into `$HOME/.local/include/capnp` on macOS `x86_64` wheel runners so `capnp compile -I "$(dirname "$(command -v capnp)")/../include"` resolves `/capnp/c++.capnp` during wheel tests without exposing conda C/C++ headers.
- Write each gp-state archive to a temporary unique to that save.


## 1.5.2 - 2026-12-21

### Fixed

- Reject non-positive and non-finite length-scale candidates before Cholesky factorization in `PathHessianGP.fit` and `ChirpedPathHessianGP.fit`, catch `LinAlgError` during triangular solves in `ChirpedPathHessianGP.fit` and `JointEFH.log_marginal`, explicitly symmetrize predicted path Hessians and equilibrated cokriging Gram matrices, and clamp energy posterior variance with the guarded signal variance in `ManifoldEnergyForce.posterior`.
- Skip a path-Hessian length whose solve reports a singular matrix.
- Stage macOS wheel prerequisites (`openblas`, `libomp`, and `zstd`) into `$HOME/.local/macos-deps` with SIP-safe `delocate-wheel` library lookup, using prebuilt `conda-forge` binaries via `micromamba` on `macos-15-intel` (`x86_64`) to avoid multi-hour Homebrew source builds while keeping Apple Clang linked to `/usr/lib/libc++.1.dylib`.
- The manifold energy-force posterior Hessian is averaged with its transpose so floating-point rounding in the outer products cannot leave it asymmetric.


## 1.5.1 - 2026-12-20

### Fixed

- Bump the bundled `rgsafemath` wrap to `v0.10.1` (`27864e10`) for AArch64 NEON wheel builds, restore `capnp` in macOS cibuildwheel provisioning (`scripts/cibuildwheel_macos.sh` and `pyproject.toml`), place `#pragma clang fp contract(off)` at function-body scope in `gpr/linalg/SafeMath.h`, align `docs/cli_overrides.toml`, `.lychee.toml`, `docs/orgmode/tutorials/first_gp_dimer.org`, `python/gpridge/dimer/_driver.py`, and Python/R/Julia/Rust binding tests with current hardened behavior and marginal-likelihood iteration tolerances, and format the touched C++ sources to match the CI `clang-format` profile.
- The version checker accepts the PET-MAD s model version field in the petmad benchmark manifest.


## 1.5.0 - 2026-12-20

### Added

- Add `SpectralMaternPullbackKernel::evaluateGeometryFolds` and `GeometryFoldResult` for exact whole-geometry and multi-geometry block cross-validation using in-place active-suffix triangular solves and thin Householder QR (`L^{-1} E_B = Q R`) without forming the full inverse or rounded normal matrix.


## 1.4.0 - 2026-12-20

### Added

- `gprn` and `gprd` take `--gp-metric-kernel <soap|ace|morse>`, which adds the Matern pullback kernel of a descriptor chart to the active correction candidates. Its zero-separation gradient covariance is the ridge-regularized pullback metric of the chart. The kernel's hyperparameters are fitted on the conditional likelihood of the background posterior, and the candidate is compared alone and on top of the selected correction by conditional NLML and whole-geometry LOO. `--gp-metric-kernel-only true` uses it alone. `GaussianProcessRegression::setMetricKernel` is the library entry point.

### Changed

- The `gprn` and `gprd` drivers are split into several source files under `drivers/gprn` and `drivers/gprd`, with `main_neb.cpp` and `main.cpp` left as the entry points. The command-line tests link the driver objects instead of compiling each driver a second time.
- The secant-Hessian help names the 1e-12 and 1e-8 curvature floors as code 9, `RGMIN_HESSIAN_CURVATURE_REFUSED`, and the rgmin status paragraph stays only on the native library ABI page.
- Upgrade the bundled `rgsafemath` wrap to cross-architecture 0-bit exact v0.10.0 (`0e225ed`, along with `linkcell` v0.8.7, `minimage` v0.3.5, and hardened `rgconf` `3844e00`): wrap exact-GEMM residual, Loewner goal-certified GP posterior / selective PCG refinement, RGO1 ordered reduction, hardware topology, dispatcher, certified symmetric GEV refinement (`symGev*`, `ogitaAishimaSygevRefine`), and equilibrated SPD iterative refinement (`spdSolveRefine`) APIs in `gpr::safemath` (`gpr/linalg/SafeMath.h`) with hardened pure-C++20 fallbacks; switch all eight Eigen `MatrixXd` wrappers (`ruizEquilibrate`, `gemvDot2`, `gemmDot2`, `ozaki2Gemm`, `gemmExactResidual`, `exactGemm`, `goalCertGpPosterior`, `goalCertPcgRefine`) to the zero-copy column-major `_cm` C ABI entry points; replace `GPR_SAFEMATH_NO_CONTRACT` with a zero-instruction `detail::roundBarrier` + function-scoped Clang contraction pragma so `-O3` inlining stays enabled under `-ffp-contract=fast`; add `blueNorm2Rows`; remove heap allocations from `kahanAngle`/`kahanAcuteAxisAngle` and per-element FFI overhead from `softmaxWeights`; and adopt `rgsafemath` v0.10.0 SIMD compensated reductions across `CompensatedSum.h`, `AtomicInducingPosterior.cpp`, `SpectralTrustRegion.h`, `AtomicDimer.cpp`, `SpectralApproximations.h`, and `TensorTrain.h`.

### Fixed

- A contradicted pullback-metric correction is refitted on every row acquired since the background fit. A full refit of the pair background no longer absorbs those rows and leaves the metric kernel holding only the last acquired row.
- The pullback-metric kernel takes its OAS sample count from `rgdesc_oas_sample_count` on the linked rgdesc, passing the system's atom count, frozen-atom count, and periodicity. It does not keep a copy of that rule. In a free cell the count is `min(active rows, N(N-1)/2 - F(F-1)/2)`. A periodic cell keeps the active-row count. When the band drops the pair factor, the background is rebuilt on its own rows and the metric correction is refitted on the whole acquired suffix.
- A pooled hyperparameter refit whose rows resolve no length scale now
  conditions the posterior at the fitted theta. Fitting the signal variance
  on that footprint collapsed it at a stationary point, where the measured
  forces are the jet of a critical point, and the surrogate curvature
  flattened.
- Deep links highlight the selected API declaration without requiring jQuery. The manual uses Atkinson Hyperlegible Next and supports Snapper's one-sentence reading mode.
- Eliminate nanobind shutdown reference leaks and GCC `-Wdangling-reference` warnings in `python/gpridge/_core.cpp`, fix `_hyperbolic_parts` overflow and `invert_tau` wing tolerance in `python/gpridge/instanton/chirped_kernel.py`, unify `parseJsonNumber` subnormal underflow handling across `std::from_chars` and `std::istringstream` in `managers/io/ConLatticeVectors.inl`, fix zero-rank tangent basis reporting in `RgdescPullbackChart`, raise Python line coverage above 95%, and harden GitHub Actions runner disk budgets and macOS Intel wheel builds.
- Harden numerical stability, memory bounds, MPI collectives, and language binding safety across the C++ core, drivers (`gprd`, `gprn`), C/C++ ABI (`gpridge_c.cpp`, `gpridge.hpp`), and Python, Fortran, Rust, Julia, and R interfaces: reject non-finite or overflowed inputs and empty/mismatched shapes before allocation or factorization; fix ScaLAPACK/SLATE/cuSOLVER/Arrowhead/TwoStageEigen workspace, collective, and singular-matrix edge cases; fix rgsaddle one-image buffer stride, GP-NEB/OCINEB recovery and session observation admission, and non-finite oracle handling; fix ZIP/NPY/Cap'n Proto/HDF5/TOML deserialization bounds and strictness; and add matching regression coverage and formal Lean 4/Rocq proof updates.
- Restoring an output transform restandardizes fitted targets whenever the mean or scale changes, dividing by every positive non-unit scale as a full-data rebuild does, so a subnormal or overflowing scale square no longer leaves the targets at the previous mean and scale.
- The bordered Cholesky action variance now sums its signed triple products on a lattice that covers their full exponent range, so opposite-signed low-order terms no longer cancel to a tie and the result is correctly rounded. The prior contraction is computed once and shared between the signal and the pivot.
- The rgmin ABI notes assign curvature-floor refusals to RGMIN_HESSIAN_CURVATURE_REFUSED and the same-bits no-op plus the SR1 non-finite case to RGMIN_HESSIAN_UPDATE_SKIPPED.


## 1.3.0 - 2026-12-18

### Added

- Added `--no-cite` to both `gprn` and `gprd` (matching the citation banner's suppression hint alongside `GPRIDGE_NO_CITE=1`), upgraded trace corpus ingestion to `readcon-db` C ABI 1.4 (`rkrdb_extend_trajectory_str` and `rkrdb_set_trajectory_metadata`, removing `/tmp` staging files and recording band summaries and logical source labels directly in the corpus), and fixed narrow-viewport wrapping of long symbol titles in documentation page navigation.
- Added `PreparedPullbackJoint` geometry-invariant caching, single-pass fused analytical covariance/derivative evaluation, log-space L-BFGS NLML optimization, exact closed-form LOO cross-validation, and `RgdescPullbackChart` (wrapping differentiable `rgdesc::Plan` descriptors) to `SpectralMaternPullbackKernel`, along with fast `energyDiagonal` overrides on `ConditionedKernel` and `SpeciesEnvironmentKernel`.

### Changed

- Expanded `gpr::safemath` (`gpr/linalg/SafeMath.h`) to wrap the full `rgsafemath` v0.6.0 certified binary64 surface (including exact superaccumulators, Ozaki II GEMM, certified special functions, Givens rotations, Kahan acute axis angles, and quadratic/QR/log-sum-exp helpers) with matching pure-C++ fallbacks and wired it across the GP, BO, dimer, NEB, linear-algebra, and quantum modules.

### Fixed

- A forced Krylov objective publishes its solver when the probe forecast exceeds the auto-dispatch cap and fits in the probe-matrix memory ceiling.
- Bumped `rgconf` to v0.6.0 (delegating legacy INI/token resolution in `managers/io/TomlConfigLoader.cpp` and `schema/eon_ini_to_toml.py`), fixed `dimer_search_training` argument ordering in the R bindings documentation, aligned Python test dependencies on `readcon[chemfiles]>=0.26,<0.27` and `readcon-db>=0.3.2,<0.4` for CON spec v4 parity with C++ `readcon-core`, added `capnproto-devel` to manylinux wheel builds, generalized ABI struct-size output matching for macOS, and expanded C++ theory/how-to documentation for `SpectralMaternPullbackKernel`, `RgdescPullbackChart`, and `gpr::safemath`.
- Configuring atoms again drops frozen atoms a previous call left active.
- Fixed Python wheel and sdist packaging across Linux and macOS: installed `gpridge/instanton/chirped_kernel.py` in `python/meson.build`, built `linkcell` exception-handling statically (`eh_shared=false`) so repaired wheels do not miss `liblinkcell_eh.so`, added an RFC 8259 locale-independent double parser fallback in `managers/io/ConLatticeVectors.inl` for Apple libc++, hardened `scripts/cibuildwheel_manylinux.sh` `dnf` installs against transient EPEL mirror 404s, disabled unrelated Homebrew auto-upgrades in `scripts/cibuildwheel_macos.sh`, and removed the invalid `pp*` cibuildwheel skip selector.
- Sanitized `[oracle.plugin]` custom potential labels before `rgconf` TOML validation in `TomlConfigLoader`, and fixed Clang ASan+UBSan+LSan sanitizer preload and test cleanup so `libclang_rt.ubsan_standalone` is not dual-preloaded alongside `libclang_rt.asan`.


## 1.2.0 - 2026-12-17

### Removed

- The unused fast_float header and its third-party notice are removed.

### Added

- A GP fit with the principled nugget can hold that nugget at the value of its current factor (`freezePrincipledNugget`). The nugget otherwise follows the row count and changes every diagonal entry with a new row, so a factor carrying it could never be extended: each fixed-hyperparameter update refactored from scratch on the host. Frozen, the update borders the factor by the new rows on the host and on the device and equals a full factorization at that nugget.
- A training-set bound and a user row selection reach the dimer from every binding: the C API adds `gpr_training_config_t` (FPS-EMD bound `max_observations` and a `gpr_retain_rows_fn` callback with user data), `gpr_training_config_defaults` and `gpr_dimer_search_training` (ABI 1.28); the C++ header adds `dimer_search_training`; the Fortran module adds `TrainingConfig`, `gpr_retain_rows_interface` and an optional `training` argument of `gpr_dimer_search`; Python adds `AtomicDimer.set_max_observations` and `max_observations` next to `set_training_policy`; Rust, R and Julia expose the same struct and the two functions.
- Added `SpectralMaternPullbackKernel` with unit coverage (`test_spectral_matern_pullback_kernel`) for spectral pullback covariance construction.
- Added `gpr::Scaled` kernel operator, fit-scoped `SpeciesEnvironmentKernel::PreparedSparseJoint` geometric invariant caching with learnable pair covariance scaling in `selectEnvironmentResidual`, and closed-form Oracle Approximating Shrinkage nullspace residual variance (`SpectralMaternPullbackKernel::oasResidualVariance`) with residual hyperparameter derivatives.
- Added composable continuum-PDE kernels (`RationalQuadratic`, `WendlandC2`, `WendlandC4`, `PolynomialKernel`, `PeriodicKernel`, `SpectralMixtureKernel`, `SumKernel`/`ProductKernel`/`ScaleKernel`/`FeatureMapKernel`, and matrix-valued `HelmholtzVectorKernel`), spectral/low-rank approximations (`OrthogonalSpectralFeatures` ORFF, `PivotedNystromGP`, and fused-L1 OpenMP `KroneckerSpdeField` with spectral Woodbury posterior mean and 1D/2D/3D FVM TPFA, Gauss-Lobatto spectral-element, and B-spline builders), Tensor Train methods (`TensorTrain` OpenMP TT-SVD, TT-rounding, incremental `appendSnapshot`, alternating maxvol TT-Cross, and `TensorTrainGPR`), sparse surrogate methods (`SparseWendlandGP`, `ScaledVecchiaGP`, `KroneckerKissGP`, and `SmolyakSparseGrid`), single-Cholesky `SharedFactorKriging` with online marginal-likelihood BMA under `gpr/bo/`, and fast structured `gpr::linalg::linop` operators and preconditioners (`ToeplitzFftOperator`, `CirculantPreconditioner`, OpenMP/BLAS-3 `KroneckerOperator`, `KroneckerSpectralPreconditioner`, `VecchiaPrecisionOperator`, `StructuredInterpolationOperator`, `SparseMatrixOperator`, `LowRankFeatureOperator`, pre-indexed OpenMP `TensorTrainMpoOperator`, `KroneckerSpdeOperator`, `DeflatedPreconditioner`, `randomizedNystromPreconditioner`, `hutchinsonPlusPlusTrace`, `stochasticLanczosLogDet`, active-column compaction in `batchConjugateGradients`, and BLAS-2 GEMV `partialPivotedCholesky`).
- Exposed `gpr_sgp_noise_reduction_checked` at C ABI 1.27 across C, C++, Fortran, Rust, R, Julia, and Python (`ScalarSurrogate.noise_reduction`) to score the decrease in latent predictive variance from separately reducing each observation's noise variance without refitting.
- Optional `OmniPotentRPC/rgdesc` integration (`-Duse_rgdesc=auto|enabled|disabled`) adds pure-Rust differentiable SOAP and pair descriptors (`RgdescEnvironmentDescriptor` and `include/gpr/rgdesc_adapter.hpp`), superseding `featomic` when present for `--gp-environment-residuals` and `--gp-atomic-environments`.
- Optional `OmniPotentRPC/rgsafemath` integration (`-Duse_rgsafemath=auto|enabled|disabled`) and `gpr/linalg/SafeMath.h` provide Kahan Sec. 12 acute axis angles, Machler (2012) `log1mexp`, cancellation-free harmonic bead phase deficits, compensated `sum2`/`dot2`, shifted `logSumExp`, and rank-invariant superaccumulator reductions, eliminating `acos(|u . v|)` precision loss in dimer and OCI-NEB rotation convergence checks.
- Species-environment covariances can use a Matern 5/2 radial function (`GPR_ENVIRONMENT_MATERN52`, or `SpeciesEnvironmentKernel::setMatern52`). Energy, forces, and log-length derivatives follow it on the host and in batched assembly. The analytic mean Hessian is not provided for that kernel.
- The GP dimer bounds its training set to 128 configurations by default in gprd (`--gp-max-observations N`, 0 for every configuration) with the FPS-EMD selection of the ChemPhysChem method: the latest configurations, then the one farthest in EMD from those kept, down to seven eighths of the bound so the following rows append to the factor. The soft-mode walk applies the same bound to the rows it measures. A 37-atom dimer had reached 227 configurations, 25000 joint rows and 5 GB per matrix, which a 12 GB GPU could not hold.
- The installation page describes a release build with vectorisation, Eigen BLAS and FlexiBLAS, Meson 1.8, and `-Duse_hdf5=false` where HDF5 is older than 1.12. The performance page records a one-thread LJ38 measurement on an Intel Xeon with 8 CPUs: the option-off Eigen build, serial BLIS 0.9.0, OpenBLAS 0.3.26 and reference BLAS 3.12.0. The first 575-row refit under a cap of 20 returns after four L-BFGS steps, and that median is above the one-step cap on every backend. The order at both caps is Eigen, then serial BLIS, then OpenBLAS, then the reference BLAS. A BLAS build can move a trajectory at rounding level, and the default build remains the reference for call counts.
- `-Deigen_use_blas=true` defines `EIGEN_USE_BLAS` and `EIGEN_USE_LAPACKE` and links `liblapacke`. The default stays off and is the reference for documented call counts. With the option on, an optimiser trajectory can move at rounding level, and the tests that pin one rounding exit 77. Documentation examples link `liblapacke` when the option is set. The option together with `-Duse_rgpot_uma=true` or `-Duse_rgpot_metatomic=true` is a configure error, and the message names each of those options that is on, because `liblapacke` loads `libopenblas.so` through `libblas.so.3`.
- `GPDimer` reports the final dimer orientation, its curvature, and the absolute saddle energy beside the existing relative `energy_eV`. `final_orientation` is a unit vector with the same shape and atom order as the positions, `curvature` is the curvature along that mode, and `absolute_energy_eV` is the oracle energy already stored at the returned saddle. `AtomicDimer.get_final_orientation()` returns that mode for the moving atoms, in the same order as `get_final_coord_of_mid_point()`.
- `gpr_model_posterior_covariance_batch` and `gpr_model_posterior_covariance_batch_checked` return the joint posterior covariance of the energy and gradient channels over a batch of points (C ABI 1.27): one row-major matrix of order `n_points * (1 + n_coords)`, every energy first and then each gradient column, so `a^T K a` is the posterior variance of any linear functional of those energies and gradients. It is the covariance of the latent function, without observation noise or the reported-variance calibration, so its diagonal is not `gpr_model_posterior_variance_batch`. The C++ wrapper, Fortran, Python, Rust, R and Julia bindings expose it as `posterior_covariance_batch` or `model_posterior_covariance_batch`.

### Developer

- Added `.editorconfig`, `SECURITY.md`, and `cog.toml`, added explicit least-privilege `permissions:` blocks to all 12 GitHub Actions workflows, and SHA-pinned `TurtleTech-ehf/meerkat` in `update_stats.yml`.
- GP-NEB checks the physical acquisition floor through gpNEB when an interior energy variance lies between the training diagonal and the physical likelihood.
- The citation guide includes a searchable bibliography and a BibTeX download. The footer links the guide and the public usage statistics.
- Updated Meson wrap pins to the latest upstream revisions: `rgsafemath` v0.6.0, `rgmin` v1.2.3 (`rgsafemath-core` 0.6.0), `rgsaddle` v1.2.3, `rgpot` (`rgconf` v0.4.0 schemas), `rgdesc` v0.1.2+, `linkcell` v0.8.6+, `minimage` v0.3.4, `readcon-core` v0.27.1+, and `readcon-db` v0.3.2.

### Changed

- The soft-mode walk that follows a refused saddle certificate in the dimer takes a trial from the GP posterior when the posterior resolves its force to the convergence tolerance and the walk's quadratic model reproduces its energy change; every other trial is measured and conditions the posterior at fixed hyperparameters, appending a row to the factor on the host or the device. Points where the walk refreshes its modes, checks the index or ends are always measured. On A100 GPUs the Birkholz set takes 1590 search calls (0.5.0: 1846) and the Baker set 1030 (1215), every search accepted and no reaction more than ten calls above 0.5.0.
- Updated bundled ecosystem wraps (`rgsafemath`, `rgdesc`, `rgsaddle`, `rgmin`, `rgpot`, `anneal`, `readcon-core` C ABI 2.0, `readcon-db`, `linkcell`, and `minimage`) to their latest revisions, migrated the `readcon-core` loader to C ABI 2.0, raised the minimum Rust toolchain requirement to 1.89, and included `rgdesc` and `rgsafemath` in offline sdist crate vendoring.
- `GaussianProcessRegression::selectCeilingEvictions` drops multiple unprotected training observations sequentially under the exact leave-one-out posterior-mean kernel norm via exact block Schur-complement updates on the precision matrix and weights without assembling unused band-query cross-covariances. Multi-hyperparameter trace derivatives reuse a single rank-local Cholesky inverse `K^{-1} = L^{-T} L^{-1}` (`gpr::linalg::dense_factor_inverse`) via elementwise Frobenius inner products instead of solving `O(P)` triangular systems per NLML gradient evaluation, and the IRC certificate helper avoids the `O(m^4)` vibrational-space dense SVD bottleneck on large systems.
- `traceInverseProduct` solves the rank-local inverse product with two BLAS `dtrsm` calls when `-Deigen_use_blas=true`. The default build keeps Eigen's triangular solve, and that build is the reference trajectory.

### Fixed

- A CON `lattice_vectors` basis is the cell the GP and the NEB oracle use. The band and trace writers keep that basis on the frames they emit. Lengths and angles still build the cell when the basis is absent, including a right-angle diagonal.
- A Cap'n Proto build compiles the rgpot factory, the engine registry and the engine ABI after Potentials.capnp.h is generated. A compile that ran first used to leave out the schema-backed potentials (ORCA, NWChem, CPMD, CP2K) with no error, and later builds kept that object. A build directory configured before this fix needs those objects rebuilt.
- A GP dimer rotation that cannot evaluate its image is no longer reported as rotationally converged. The zero angle of an unchanged axis is not a completed step inside the rotation tolerance.
- A GP-OIE search that has already recorded a force-tolerance stop, and then reaches the wall-clock limit, reports convergence status not converged. The status no longer stays at the force tolerance after that stop.
- A GP_LOCAL seed installs the saved kernel amplitude times the squared output scale as the local signal variance, in the local band's physical energy units.
- A NaN dimer axis is not a completed finite-difference rotation: the step publishes no image and is not reported as converged. An infinite axis keeps the existing store.
- A NaN endpoint made `TrustRadius::certifiedLineStep` return NaN on the Euclidean path, outside the certified alpha in [0, 1], and return 1 on the EMD path because `std::max` keeps the finite value when the other is NaN. The clamp no longer keeps that NaN, and a NaN atom displacement no longer drops out of the EMD rate. A finite step, including one whose squared norm overflows, keeps the same fraction and the sign of zero.
- A NaN radius, a non-finite training center or endpoint, and a NaN atom displacement are no longer certified as inside the trust-ball union. `std::max` dropped a NaN atom displacement to 0, and `std::min` and `std::max` turned a NaN ball into the whole segment. Finite segments keep the same covered fraction.
- A Standard or AIE band whose force lies between the requested tolerance and the oracle-noise floor is no longer reported converged when the true-PES energies are a valley. The noise-raised stop requires the same saddle-energy certificate before the climbing image is active and when an outer hook claims convergence.
- A certified dimer stop, including one whose geometry is already under the force tolerance, reports the stencil's negative eigenvector and the Cartesian Rayleigh quotient of that unit Cartesian mode, which differs from the mass-weighted eigenvalue for non-unit masses.
- A complete-stencil saddle refinement re-solved its partitioned rational-function step once when one atom would pass the translation limit. The shorter step can concentrate onto fewer atoms, so that atom still moved past the limit. The step is solved again until the most displaced atom stays within the limit.
- A dense or rank-local NLML whose value landed within an ulp of zero reported a zero hyperparameter gradient. The derivative of that finite value is kept, including where one half log determinant of 2 pi K crosses zero.
- A device GP posterior no longer keeps the assembled covariance after factorizing it, and drops the objective matrix and retired factors before it borders the factor by new rows. The peak of a long sequence of appends held several matrices of the factor's size; on a 12 GB GPU the Grignard search ran out of device memory allocating the bordered factor.
- A dimer relaxation that measures early stopping with the max-1D-log metric stops when an interatomic distance ratio reaches `ratio_at_limit`, including a ratio equal to that limit.
- A dispatched variance solve is cached against the fitted factor generation. Clearing that factor, including when rigid-motion deflation is toggled, dropped the factor and the posterior mean but left the cached solve. The next dispatched variance returned the discarded posterior while the uncached variance and the mean no longer did. The cache is now dropped with the factor, and a solve made while the factor is absent is not stored.
- A failed hyperparameter attempt restores the point that attempt started from. After a subset fit has published a feasible improvement, a later attempt that does not improve keeps that point instead of the hyperparameters from the start of the fit.
- A fitted GP treats the training factor signature as the identity of its predictive posterior. That signature records the kernel parameters, the heteroscedastic likelihood diagonal, the principled nugget, jitter, the constant kernel, and the far field, chart, and geodesic heat terms. The chart length is the packed kernel parameter while a chart is installed, and a new geodesic heat weight replaces the kernel. Mean, variance, Hessian action, and observation posterior covariance rebuild the Cholesky factor, the HS-SVD basis, or the random feature model when that identity changes. A basis without usable weights is not marked current, and a rebuild that fails stays retryable. A non-finite operator returns a non-finite prediction instead of the previous factor, and the next finite operator rebuilds. An unchanged model does not factorize again. A Cholesky factor recorded for an operator validates only the weights and HS-SVD basis solved for that same operator, so a factorization that leaves the previous weights in place solves them again or rebuilds the basis before the posterior is marked current. The objective reuses a resident Cholesky only when that factor's signature matches the live operator. The Python predict paths rebuild from the fitted training set when those weights have been cleared.
- A fixed random-feature count trains on the standardized residual about the prior mean, the same coordinates as the squared-exponential magnitude. Predictions add the output mean and scale back, and multiply the predictive variance by the squared scale, then add the physical prior. Previously the features fitted the physical residual while the kernel amplitude stayed in standardized units, so the energy variance away from the data was short by that squared scale.
- A fresh Student-t SCG evaluation factored the training kernel but left the end-of-run conditioning line at zero. That line now records cond(K) and max|alpha| from the factor the evaluation just computed.
- A frozen atom one lattice vector from a moving atom is removed before activation. On a periodic cell a frozen atom coincides with a moving atom when the minimum-image distance is within rounding of the periodic wrap, and also when the periodic rows rebuild the separation within the bound; open cells keep the Cartesian check.
- A frozen atom separated from a moving atom by a whole number of periodic cell rows is removed before activation when the minimum-image wrap exceeds the rounding bound and the periodic rows rebuild the separation within that bound.
- A full-atom GP seed sliced onto a band with a frozen atom keeps the fitted kernel stored in that file. The moving-coordinate rows replace the observation table, and the signal variance, output mean and scale, likelihood noise, and kernel identity stay on the packed state.
- A full-atom dimer seed is sliced to the moving coordinates before the width check, including when a frozen atom sits between moving atoms. A moving-width table is unchanged, and any other width is still refused.
- A full-data rebuild with the random-feature count set back to 0 drops the feature model from an earlier fit, and a layered model drops it as soon as the count is 0. A Laplace-slice mean then matches a model that never requested features.
- A fully refused GP-OIE acquisition still counts in `oracle_calls` and still advances the consecutive oracle-failure bound when that refusal is the outer's only evaluation. An accepted measurement in the same outer, such as a climbing step, does not advance the bound. A wall-clock limit that stops an acquisition batch counts each callback that already returned.
- A held NEB spring rest is dropped when a fixed-atom-masked chord is not positive, so the plain spring is used, and a refined OCINEB restart stores that empty rest vector. The climbing-image midpoint rest uses the same free chord.
- A hyperparameter objective with output normalization off borrows the training Cholesky factor in the scaled-target frame. Leaving that frame, including a stationarity probe and a fit that hits its wall-clock limit, drops the borrowed factor. The fit rebuilds the posterior of the hyperparameters it publishes, so a variance read is that posterior.
- A measured oracle force equal to the convergence tolerance was accepted as below it. The band now stops only when that force is under --converged-force.
- A negative output scale still produced a resolution floor, because the guard tested the square of the scale. The scale itself must be finite and positive. A negative scale leaves the floor unset on the band and on the dimer, which share one conversion. An invalid scale does not fall back to a unit scale.
- A non-finite `jitter_sigma2` is rejected by `initialize`, `setJitterSigma2`, and the C API model init. The Cholesky factor added jitter only when the value compared greater than zero, so a NaN jitter was left off the diagonal and the posterior matched a model configured with no jitter. The optimization objective frame keeps the saved finite jitter when scaling would overflow, and restores that jitter and the likelihood variance if the objective exits by an exception.
- A non-finite interior energy leaves the barrier unknown, the GP-OIE dimer runs only on a climbing image, and a monotonic band records that whole-band force stop.
- A non-finite residual energy stores an output mean of zero, and a sum of finite energies that overflows is recentered so the stored mean stays the arithmetic mean. Subtracting a non-finite ZBL or Morse prior from training targets is refused.
- A nonpositive activation distance keeps frozen atoms that are already active and activates every inactive frozen atom.
- A periodic band stores the product on the reactant minimum image, and the local band chooses its atoms and their neighbour shell with that image. An atom that crosses the cell is no longer a long Cartesian jump, and a neighbour across the boundary stays inside the grow radius.
- A periodic band's chord leak, spring rest lengths and arc-length resampling follow the minimum-image chords the tangent and the springs already use. A hop across the cell is no longer counted as a kink, and a refined image is placed on the short chord.
- A prediction that throws while a train checks whether a collapsed output scale hides the observed force no longer fails that train; the train keeps its first fit. A kept retry still reports only its own fit iterations.
- A prior-free marginal-likelihood fit with output standardization off now decides whether to continue a failed start by comparing its noise with the squared RMS of the centered targets, one variance of the objective frame, instead of with 1. A raw noise of a few energy units can be the improved, signal-dominated point when the targets are wider than 1, and the restart now continues from it: a short fit of a noisy dimer whose optimum noise sits above 1 reaches that optimum instead of reporting that the optimizer did not converge. When the targets are narrower than 1, a start whose noise lies between that squared RMS and 1 is now reseeded. Fits with output standardization on are unchanged.
- A query coordinate that is NaN no longer coincides with a training geometry. The HS-SVD match used an infinity norm, which keeps a finite prefix when a later component is NaN, and then replaced the posterior with that row's latent variance. The Schur floor, which reports a NaN entry as +inf, skipped the channel because the replacement had already claimed it. Both geometries must be finite before the norm is compared.
- A refined periodic band holds the spacing of its resampled chords on the minimum image. The springs then keep the short chord the refinement placed across a periodic boundary.
- A rejected parameter-search call no longer installs the search object. `gpr_psearch_best_checked` before any observation, and `gpr_psearch_observe_checked` when a row is rejected, left the axes fixed, so a later `gpr_psearch_set_allowed_values_checked` failed even though no row was recorded. The trial is published only after the call succeeds.
- A stalled NEB band is reported converged only when the bead it returns has an oracle force below --converged-force. A dimer hook, a local-band restore, and the carry-springs fallback do not replace that force.
- A test build with do_install off still places liblinkcell and libminimage beside librgpot. The sanitizer job uses that option, and the Morse factory test loads linkcell from that directory. A build that neither installs nor tests, such as the Python wheel, does not fetch or build them.
- A training-policy prune keeps the rows that ride behind an image model's selected prefix, including the energy and gradient stored on each of those rows.
- A warm-started `gp_minimize` no longer records a prior seed energy in `energy_trajectory`. That list is the oracle energies of this run, so its length matches `oracle_calls` when every call returns a finite energy. The seed still supplies the returned geometry, energy and gradient when the run makes no new call.
- Acquisition compares reported energy variance, and adds the IMSPE and band-action observation nugget, to the fitted likelihood in physical units. The training diagonal is that likelihood divided by the squared output scale.
- An INLA train reports that mode search's Newton steps, and "budget" only when the search used its step cap without meeting its gradient tolerance. A chemistry-factorized grid that selects a scale and an atomic-environment fit report that search, not a previous rgmin budget.
- An OpenMP prediction contraction keeps a throw inside the parallel region and rethrows it afterwards, so a train whose collapsed-scale force check throws keeps the base fit.
- An SCG hyperparameter fit that met its step and objective tolerances on the last allowed iteration was reported as an exhausted iteration budget and retried with L-BFGS. That iteration is convergence.
- An installed librgpot records the Cap'n Proto rpc library directory on its runpath, so gprn and gprd still start after install when that library is outside the default linker path. The directory is appended to the run path the library already has, and meson install --dry-run leaves the library unchanged.
- Bayesian model averaging adds the extra noise of a query row that matches a robust or virtual geometry once, on top of that component's grid noise, when it reports predictive variance.
- Bayesian model averaging treats each log10 grid noise as the only homoscedastic observation noise on that kernel. The training covariance leaves the uniform likelihood variance off that kernel and keeps the extra noise of virtual and robust rows, the query prior is the kernel diagonal after the principled nugget is divided out and adds that grid noise once under the predictive variance convention, and the mixture-mean Hessian adds the grid noise once.
- Both drivers report citations through the registry. The dimer reads pruning from its active configuration. A band prepared without a search does not cite climbing or pruning.
- Climbing-image selection leaves the spring on every interior image unless the highest one lies strictly above the higher endpoint.
- Coincident Bayesian quadrature leave-one-out matches a refit that drops that reading, for Gaussian and Student-t posteriors, including extra noise and jitter.
- Enabled single-rank resident factor reuse in `observationBandInfluence` and `selectCeilingEvictions` under ScaLAPACK and reconstructed `trainingCovarianceForTesting` from the cached distributed Cholesky factor when host storage is empty.
- Equal-arc reparametrization spaces a band by its spring coordinates when those are set, the same length the springs use. A spectator jump no longer sets the image spacing.
- Exact directional curvature of the posterior mean now includes the secant quadratic Hessian on the active-posterior, manifold-chart, and MAP kernel paths. That Hessian was already part of the predicted energy, the gradient, the dense mean Hessian, and the Hessian-vector product, so a curvature taken as v^T H_mu v dropped a term those channels kept.
- Fixed atoms on an NEB path no longer enter chord lengths, tangents, springs, or arc-length spacing, and the inverse-distance geodesic measures pair distances with those atoms held at the reactant. The inverse-distance segment midpoint, the OCINEB rest-length resample, and the refined spring rest length use that same free chord, so a stored jump in a fixed coordinate is not a degree of freedom.
- Fixed-hyperparameter append accepts a joint training energy stored as one row or one column. The geometry prefix is the leading coefficients in storage order, the same order covariance assembly copies, so a row of energies extends the existing factor instead of building a block taller than the matrix.
- GP-OIE counts every outer-loop oracle call that the potential was asked for, including a geometry the potential refuses, in `oracle_calls` and `oracle_calls_outer`. A measured climbing-image step that the potential refuses is counted the same way.
- GPLocalBand follows each periodic axis of the endpoints. An open axis stays open for the calculator and is a zero row of the cell the band images, so a displacement along that axis is not wrapped into the cell.
- IDPP and S-IDPP on a slab or a wire take the minimum image along each periodic axis and leave a zero row unwrapped.
- Invalidating likelihood-noise-dependent state now clears the predictive factor signature, solved-weight signature, variance solve cache, variance subset factor, and built random-feature state, so a noise round-trip or output-transform restore rebuilds instead of reading stale caches. Changing the output transform through `restoreOutputTransform` or `setHyperparameters` restandardizes the stored training targets to match the live transform. Discarding a stale predictive factor clears the full HS-SVD basis state and bumps the Laplace model revision so Laplace posteriors do not reuse stale factors after operator edits, and auto-selected random-feature models rebuild in standardized coordinates when hyperparameters change.
- Isolate ScaLAPACK and installed IRA shared libraries from conda-forge shared OpenBLAS (`libopenblas.so.0` and `libblas.so.3`/`liblapack.so.3` aliases) on in-process Torch/UMA builds. `meson.build` now avoids CMake's `-llapack -lblas` injection when static `libopenblas.a` is active, strips OpenBLAS-backed `DT_NEEDED` entries from a private `libscalapack.so` copy while exporting its referenced Fortran BLAS/LAPACK symbols (plus IRA's `dgeev_`/`dgesvd_`) from `libgpridge.so` with `cblas_*` hidden, installs the stripped `libscalapack.so` and `libira.so`, prefers the sibling stripped `libscalapack.so` in `ScalapackLib`, and checks `ldd` mappings in `check_openblas_hidden.py`.
- Julia wrappers that pass a model handle into `ccall` (all `model_*` functions and `htst_half`) root the model across the call, `model_fit_stop_reason` keeps it rooted through `unsafe_string`, and `model_init` also roots the atoms handle that `gpr_model_init` reads, so a finalizer cannot free either object during the call.
- Julia wrappers that pass an `Atoms` handle into `ccall` (`atoms_n_moving`, `atoms_n_pairtypes`, `neb_search_periodic`, `dimer_search`, `neb_search_gp`, `neb_search_gp_potential`, `neb_search_local_potential`, `neb_search_periodic_potential`, `ocineb_search`, `minimize`, `dimer_search_raw`, and `dimer_search_potential`) root the `Atoms` object across each call so a finalizer cannot free it while the C function is running.
- Laplace hyperparameter weights follow the negative log joint. `LaplaceINLA::fit` subtracts the log prior from the negative log marginal likelihood of a Gaussian or Student-t model, so a grid point with a better marginal likelihood receives more posterior weight. The closed-form paths had returned the log likelihood, which inverted that ratio while leaving the prior difference in place.
- Moved `GaussianProcessRegression::optimizationDeadlineReached` out of line to remove the remaining `#ifdef GPR_LINALG_SCALAPACK` inline ODR discrepancy in `GaussianProcessRegression.h`.
- Numeric `gprn` and `gprd` options require the whole token to be the number, so a unit suffix such as `0.05eV/A` is an error instead of a silently truncated value. Scientific notation, signs, explicit zeros and the non-finite tokens a later range check rejects are unchanged.
- PotentialWrapper::from_rgpot publishes the posterior energy standard deviation ActiveGPPotential already returns. A positive value on that channel is squared back to a variance before the wrapper takes its one square root; other surfaces still take one root of a variance.
- Python ``predict``, ``predict_variance``, ``predict_full``, ``calculate_potential`` and ``calculate_variance`` return energies with shape ``(n_queries, 1)``. A multi-row query used to come back as one row, so ``E[:, 0]`` held only the first energy.
- Python reads of the energy variance interval, the prediction factors, and the noise floor rebuild a discarded posterior before they consult it. The batched posterior variance and mean Hessian use that same rebuild, so a refined harmonic half continues after a likelihood noise edit. A model with no fitted rows still reports that it has not been trained.
- Random-feature gradient noise maps the standardized nugget into physical units before comparing it with the likelihood and the 0.01 eV/A floor, so that floor no longer follows the energy scale.
- Scheme II also rejects a product whose input operand byte span overflows. `Context::gemm`'s leading dimensions `lda` and `ldb` reached `Context::Impl::prepare` unchecked: a leading dimension whose byte stride wrapped read the wrong operand column instead of throwing, the same failure the output span check closes for `ldc`. Both leading dimensions are now checked against the same bound, in `gemm` and in `prepare` itself, before either operand is read.
- Scheme II reconstruction rejects a column-major span whose column step does not fit in a pointer offset. A leading dimension of 2^61 or 2^62 still fits in a 64 bit element index, so a later column was written on top of the first. An empty span returns before that pointer is formed, including a zero row count at a leading dimension of 2^59. As in the Scheme II product, a leading dimension below the row count or below 1 is rejected, and the dimensions are checked before their product is formed.
- Scheme II rejects a column-major span whose byte length, ((n - 1) * ld + rows) * sizeof(double), or whose column step ld * sizeof(double), does not fit in a pointer offset. A leading dimension of 2^61 or 2^62 still fits in a 64 bit element index, so a later column was written on top of the first for a zero and a nonzero inner dimension, including a single row, and the call returned. The training product C ABI uses the same check before it copies the result.
- Scheme II residues checks the task window before it forms an operand pointer, and Scheme II run rejects a window whose row0 + m or col0 + n would wrap and a negative task size. The comparison is offset <= extent and count <= extent - offset. An empty task is still skipped.
- Scheme II run rejects a column-major span whose column step does not fit in a pointer offset. A leading dimension of 2^61 or 2^62 still fits in a 64 bit element index, so a later column was written on top of the first. An empty task is skipped before that pointer is formed, including a zero row count at a leading dimension of 2^59.
- Source distribution and wheel toolchains install Cap'n Proto (`capnproto` on Ubuntu and AlmaLinux 8 EPEL, `capnp` on macOS) for `rgdesc`/`rgconf` schema codegen, remove Ubuntu's non-PIC `libzstd.a` so `zstd-sys` links the shared library, and point offline sdist builds at `subprojects/cargo-home`. The `readcon-core` wrap patch queries the configured `CXX`/GCC driver before falling back to host `g++` for `libstdc++.so` and `chemfiles_atom_view.cpp`. `easybuild/generate_easyconfig.py` hashes archives with chunked `hashlib.sha256` so it runs on Python 3.9 login nodes, and the large-file history audit allows C++ source files up to 2 MB.
- Student-t models record the posterior quadratic with the per-row likelihood variance, including heteroscedastic geometry noise, so the HS-SVD variance prefactor and hyperparameter data-term scale match the covariance the posterior inverts.
- Student-t predictive variances use the prefactor (2b+S)/(2a+n-2) of the posterior the model conditions on, including the HS-SVD variance path and after an append, a noise rebuild, or a hyperprior edit.
- The Bayesian model averaging noise grid is centred on the training-unit likelihood variance when every grid point is finite and positive, otherwise on the likelihood noise subtracted from the kernel diagonal, and otherwise on 1e-6.
- The GP-NEB perpendicular true-force residual used for MEP convergence and climbing-neighbour recovery is the path convergence norm, the same eV/Å measure as the climbing-image force.
- The GP-OIE posterior threshold is a fraction of the physical signal variance. Chain and band energy variances are physical, while the kernel amplitude stays in training units, so the threshold is the uncertainty fraction times the squared output scale times that amplitude. The band posterior check and the MMF quiet test share that threshold. A unit output scale is unchanged.
- The HS-SVD energy-variance interval includes the Student-t posterior prefactor, so its endpoints enclose the scaled predictive energy variance.
- The Matérn 3/2 force-force block of a stationary chart kernel, and the closed-form Matérn posterior-mean gradient and Hessian, take their finite limits at zero separation. A coincident geometry and a query on a training centre stay finite where that limit exists, including a Matérn 3/2 Hessian with zero gradient weights and a Matérn 5/2 Hessian with gradient weights. Forward-mode differentiation through the square root refuses the centre, and a Matérn 3/2 Hessian with a nonzero gradient weight has no limit there.
- The ORCA potential factory lowers PotentialConfig.orca the way rgpot orcacFrom does. The first method token is the method, later tokens join keywords, a leading '!' is dropped from a one-line keyword list, and a multiline value keeps '!' lines as keywords with the other lines as blocks. Keyword line endings are folded to newlines before that split. An empty or whitespace method is left empty for ORCACPot to record. keepFiles true is refused. The session also carries basis, charge, multiplicity, nprocs, maxcore, the executable, the scratch directory, the timeout, and restart.
- The Rust registry job installs the LAPACK runtime that libgpridge links.
- The active-set ceiling reserves the reactant and product rows first, then strides the remaining slots across the interior images, and does not keep more rows than --gp-adaptive-prune-max.
- The cutoff and far-field Alpha-K mean reads the inverse length scales stored with the prepared posterior, the same way a dense Alpha-K cache already stores inv_l2.
- The device GP posterior keeps its Cholesky factor in an allocation with room for a quarter more rows, assembles the covariance into it and factorizes it there, and borders the factor in place when rows are appended. A device that could hold the factor once ran out of memory holding the covariance, the old factor and the bordered copy: on a 12 GB GPU the Grignard search failed near 27000 training rows. When the factor still has to grow and the device cannot hold the old and the new allocation together, the old one is staged through the host. If an allocation still fails, that training set and every larger one are conditioned on the host for the rest of the run instead of ending the search.
- The dimer IMSPE gate compared a physical force-variance reduction with the likelihood variance stored in standardized training units, and conditioned that reduction on the same training-unit value. Under output standardization the two differ by the squared output scale, so a near-duplicate below the physical noise was appended when its reduction only cleared the smaller training-unit floor. The reduction and the absolute threshold now use the physical likelihood variance. The dimensionless noise-to-signal floor is unchanged.
- The dimer's soft-mode walk follows the mode it maximizes among eligible modes: when the lowest curvature is negative, each step maximizes the mode with curvature at most half the lowest curvature that has the largest overlap with the one maximized at the last accepted step, instead of always taking the lowest mode or following a positive or much softer mode downhill off the ridge. Restricted partitioned RFO accepts a maximized mode that is not the lowest.
- The end-of-run conditioning line is the running maximum of cond(K), estimated from the Cholesky diagonal, and of max|alpha| across SCG NLML evaluations. Only the rank-local SVGD evaluator updated those maxima, so a dense Cholesky SCG evaluation left both at zero. The SCG solve now records the same estimate from the factor it used.
- The factory test builds liblinkcell and libminimage together with its executable. A named-target compile followed by meson test --no-rebuild still runs the Morse case.
- The force check prefers a training row at the image's coordinates over an earlier neighbour that only lies inside the coincidence window.
- The initial band restores a training row only when the stored coordinates are the image's coordinates. A neighbour inside the training-set window is measured again, and the stop check reads that measurement.
- The inverse-distance cache misses when frozen positions, moving or frozen atom types, the pair-type map, or the active pair-type count differ from the geometry that filled it. Length scales stay out of the key.
- The inverse-distance cache, which the squared-exponential covariance reuses while length scales change, now misses when frozen positions, the active frozen set, atom types, or the pair-type map differ from the geometry that filled it. Moving coordinates and the cell were already part of that check, including a triclinic cell. Length scales stay out of the key, so a fit can still reuse inverse distances while only those scales change.
- The inverse-distance segment metric evaluates 1/r at the minimum-image midpoint of a periodic band. An atom stored across a cell edge, or a pair that straddles the boundary, no longer takes the long Cartesian separation. An open axis stays unwrapped.
- The local band uses one duplicate distance for the history, the live model, and a rebuild. A repeat overwrites that history row and does not drop another.
- The optimization objective frame restores the output-noise variance saved at entry when it has scaled the targets, and it restores the Sexpat signal variance and length scales saved at frame entry. A fit that left the objective by an exception had left `getSigma2()` and the signal variance in the frame's scaled units, and a fallback return without a trailing noise parameter had left `getSigma2()` scaled. A completed fit still installs its unscaled parameters afterwards.
- The pair baseline multiplies its cubic B-spline by a C2 quintic envelope that is zero, with zero slope and curvature, at the inner radius and at the cutoff. Energy and force no longer jump when a pair crosses either radius.
- The pair-spline surrogate keeps each listed pair's minimum-image shift and near/tail partition on the geometry being evaluated. A reused list recomputes the shift even when the atoms return to the rebuild origin, and a local rebuild recomputes a shift it would otherwise keep. A pair that would cross the near/tail split rebuilds the list, so the tail linear model is not applied to a pair it was not built for.
- The random-feature model puts the Gaussian likelihood variance on gradient rows when it exceeds both the nugget and the 1e-4 floor, as the exact posterior does. Gradient rows previously took only the larger of the nugget and 1e-4. Automatic feature selection derives its energy and force tolerances from the same noise, so a likelihood above 1e-4 changes them, and selection refuses when the gradient noise standard deviation reaches the 0.0514221 eV/A force tolerance. A likelihood at or below 1e-4 gives the same results as before.
- The relative variance-accept cap is the relative tolerance times the physical signal variance. Posterior energy variance is physical. The kernel amplitude stays in training units. The cap multiplies that amplitude by the squared output scale. A unit output scale is unchanged.
- The saddle-polish report `quadratic_correction` is `1/2 g^T H^{-1} g` on the rigid-motion complement, the energy the remaining force still hides.
- The square-root Student-t magnitude prior keeps a finite derivative in the packed log coordinate when the amplitude is a tiny positive double. The classic length-scale prior curvature does the same for a tiny length. Both used to overflow by dividing by the natural scale inside the chain rule from that scale to its logarithm.
- The training energy scale is the second moment about the mean. A constant added to every energy no longer cancels that moment, so posterior means, forces and variances stay the same when the energy zero moves by 1e4 to 1e6 eV. An ordinary sample moves only by the rounding of the old sum of squares, which can change how many oracle calls a search takes.
- The wheel source distribution no longer applies
  `plugin-float-charconv.patch`.
  The pinned rgpot already parses plugin configuration numbers with
  `strtod_l` on Apple libc++.
- Toggling rigid-null deflation on a fitted model leaves it without a posterior until the next factorization. Prediction no longer factors the training rows again under the new setting on its own, so the mean stays non-finite and the dispatched variance falls back to the prior until the model is factored.
- When a collapsed output scale hides the observed force, a failed hyperparameter fit retries once with the gradient-implied output-scale floor and keeps that retry only if it converges and predicts the force.
- When random features replace the exact posterior, predictive variance now includes the likelihood nugget. Latent variance and the joint feature covariance stay the noise-free feature posterior.
- When random features replace the exact posterior, the batched mean Hessian is the cosine-feature Hessian and the joint observation covariance is the feature posterior. Both previously followed the cleared exact factor: the batch Hessian was refused, and the joint covariance was the kernel prior.
- With climbing-image convergence off, a GP-NEB band now stops only when the maximum NEB force over every interior image is under the force tolerance. A single quiet bead no longer ends the search.
- `--gp-seed-con-forces` keeps a periodic product's stored energy and forces when the band places that product on the reactant minimum image. An orthorhombic or triclinic half-cell tie is that image too, and so is a product left on the coordinate the file stored. The search no longer buys another endpoint evaluation for a geometry the CON already named.
- `--gp-seed-con-forces` stores the energy gradient of a CON force section. The section holds Cartesian forces, and both gprn and gprd were copying those columns into the gradient slot. The observation archive already flips that sign when it reads a force section back. A seeded model trained the surface with the force in place of the gradient, and gprd kept that vector as the supplied midpoint, so the first evaluation skipped the oracle.
- `GPMinimizer` now backtracks from the previous inner iterate instead of proposing surrogate convergence when a descent step lands on an unmeasured higher-energy prior-mean plateau.
- `GaussianProcessRegression.predict_hessian` and `predict_hessian_action` reject a coordinate length other than the trained width with `InvalidArgumentError` before the mean-Hessian product. A shorter or longer vector used to abort inside an Eigen dimension check, or read past the trained operator when that check is compiled out.
- `GaussianProcessRegression::selectEnvironmentResidual` passes `use_matern52` directly to the `SpeciesEnvironmentKernel` constructor instead of calling the non-const `setMatern52` setter through `std::shared_ptr<const SpeciesEnvironmentKernel>`, fixing compilation when `use_rgdesc` is enabled.
- `Observation::append` joins energies stored as one row or one column in storage order. Appending column energies to row-shaped training energies, as the fixed-hyperparameter append and `condition_fixed` callers do, no longer writes past the energy block, and energies of mismatched width raise `std::invalid_argument` before the observation is changed.
- `gpr::capi::Model::lengthscales` calls `gpr_model_get_lengthscales` when the model reports no length scales. An uninitialised model throws `GPR_ERR_INVALID_ARG`.
- `gpr::capi::NebResult::all_energies` calls `gpr_neb_result_all_energies` when the result reports no images. A null result throws `GPR_ERR_NULL_HANDLE`.
- `gpr_model_get_alpha` measures the caller buffer against `n_obs * (1 + n_coords)`. A shorter buffer is left unchanged and returns `GPR_ERR_INVALID_ARG`. When a trained model does not store a weight vector of that length, the call returns `GPR_ERR_UNSUPPORTED` and writes nothing.
- `gpr_model_init` now keeps all frozen atoms active when `actdist_fro` is zero instead of clipping them at the default dimer activation radius, fixing non-Cartesian `GprEngine` residual fits with distant reference anchors.
- `gpr_model_set_hssvd_backend` stores the posterior solver until the next successful `gpr_model_train`, `gpr_model_update` or `gpr_model_train_marginal_likelihood_checked`. A refused call leaves the conditioned solver unchanged.
- `gpr_neb_search_local_potential` rejects a non-finite endpoint and an atoms handle with no moving atom as `GPR_ERR_INVALID_ARG`, matching `gpr_neb_search_local`. A non-finite endpoint was evaluated and reported as an oracle failure, and a fully frozen atoms handle returned a band.
- `gprd --convergence-force-norm auto` keeps the norm of that search. The reference already names `auto` as the default, and the flag used to reject it.
- `gprd` stored a positive `--rff-features` count only when `--uncertainty-mode` was also set, so the default MAP arm left that count unused and kept the exact posterior. A named mode and `--rff-features auto` were already applied, and the classic profiles still reset a fixed count to 0.
- `model_lengthscales` in the R and Julia bindings calls `gpr_model_get_lengthscales` when the model reports no length scales. An uninitialised model raises `GPR_ERR_INVALID_ARG`.
- `runGpOieNeb` bounds consecutive `BestClimb` restorations that do not improve the stored climb merit, preserves accepted adjacent-MEP improvements inside the retained best-climb band when the climbing image is unchanged, and records CI-only merit into `last_outer_oracle_force` when `climbing_image_converged_only` is active. This eliminates stalled-restore limit cycles in double-ended searches. Also stabilizes HSSVD fallback handling in `AtomicDimer`, safe `Kokkos` teardown at process exit in `KokkosFactor.h`, BLAS link ordering in `meson.build`, and GPU/ScaLAPACK/cuSOLVER unit-test contracts.
- `safe::Model::lengthscales` in the Rust binding calls `gpr_model_get_lengthscales` when the model reports no length scales. An uninitialised model returns `GPR_ERR_INVALID_ARG`. The Julia `model_lengthscales` wrapper roots the model across both C calls.
- ase_potential and ActiveGPCalculator read a zero cell row as an open axis, the gpr_dimer_config_t.cell convention (cellPeriodicAxes in MinImage.h). Fully periodic and non-periodic cells are unchanged.
- gprd opened its observation archive and `--gp-seed-archive` with every atomic number in the configuration. The stored rows, and the archive gprn writes, are the moving atoms in file order. With a frozen atom present the dimer neither reloaded those rows nor persisted its own evaluations, because the archive atom count no longer matched the packed coordinate row. The composition is now that packed list. A configuration with no frozen atoms, or with every atom frozen, keeps the full list.
- gprd writes gp-state.npz with absolute oracle energies and an output mean in that same frame. The dimer trains after subtracting its energy zero, and the checkpoint records that constant in the saved mean, so a restarted search standardizes the stored rows the way the original fit did. The model still running stays in the relative frame, and a prediction made on it is unchanged by the checkpoint.
- gprd's dimer trace names each packed coordinate with the moving atom. A loaded configuration stores frozen atoms first, and the writer was reading the species, the fixed flag, and the atom id at the packed index, so a hydrogen coordinate was written as the copper it replaced and marked fixed. The potential call already gathers the moving species in file order.
- gprd's dimer trace now writes the crystallographic cell of the lattice the oracle was called with. A triclinic box was stored as its diagonal components and three right angles, so reloading the CON rebuilt a different cell. An axis-aligned box is unchanged, and a missing edge is still the 25 Å stand-in.
- gprn expands a packed moving-atom band onto the reactant frame when it writes `--write-con` and `--trace-con`. The band stores the union of atoms that move in either endpoint. The writers matched that vector to the reactant fixed-atom count, so a product that frees a frozen reactant atom wrote no frames, and `--trace-con` wrote no frames whenever any atom was frozen in both endpoints. Atoms outside the band keep the reactant coordinates and a zero force. Fixed flags stay those of the reactant template.


## 1.1.1 - 2026-12-07

### Fixed

- Preserve external RPATHs on `librgpot`, Cap'n Proto, and installed shared libraries under EasyBuild `--rpath` builds; enable OpenMP compiler and link dependencies for host-only Kokkos OpenMP builds and static `libopenblas.a`; fix `ORCACPot` factory wiring and shared `libzstd` shims.
- Preserve public layout under `GPR_LINALG_SCALAPACK`, restore the lazy factor contract, fix Bayesian quadrature Gram scaling and Kokkos deflation diagonal handling, cache Kokkos solver handles, and tighten `DevicePosterior` guards.


## 1.1.0 - 2026-12-06

### Added

- Runtime-loaded cuSOLVER and cuBLAS helpers (`CusolverEighLib` and `CusolverBackend.h`) now probe CUDA 13 shared-library SONAMEs (`*.so.13`) ahead of CUDA 12 and CUDA 11, reuse a process-lifetime `cusolverDnHandle_t` and grow-only pooled device scratch buffers across calls, and expose `allEigenvalues` (`CUSOLVER_EIG_MODE_NOVECTOR`), `choleskyLower` (`cusolverDnDpotrf`), `syrkAAt` (`cublasDsyrk`), and `peakScratchBytes()`. `easybuild/generate_easyconfig.py --backend cusolver` also accepts `--cuda 13.3.0`.
- `gprd --max-outer-iterations N` sets a positive cap on the dimer outer loop on the legacy path and on the `--pos` path. A cap of 1 stops after the opening outer iteration. The wall time from iteration 0 to iteration 1 needs a cap of at least 2. An omitted flag leaves the configured cap, whose canonical default is 300.

### Developer

- A Linux install does not require patchelf. When patchelf is absent the SONAME copy of librgpot is installed unchanged and the run path rewrite is skipped. Meson records the installed copy, so uninstall removes it. The soversion check skips when readelf is absent.
- The engine loader test checks the recorded path against the dynamic loader's own record. An empty dladdr result keeps the path passed to dlopen.

### Changed

- The macOS wheels require macOS 15 or newer on Intel and Apple silicon. The bundled Fortran runtime requires macOS 15.
- The rgmin pin accepts a stationary rejected SCG trial whose objective rise stays inside eight machine epsilons of the larger magnitude. The finite-difference SCG fixture stops at 54 steps.
- The rgpot wrap tracks develop at 69cc22c3. librgpot's soversion is 11 and the rgpot-core C ABI is 1.11, layout revision 1. The engine ABI stays 1.11, layout revision 1. Halfshell, the analytic potentials, the Fortran kernels and dependency consumers are compiled with contraction off by rgpot. The build places the linkcell and minimage shared libraries this pin loads beside librgpot.

### Fixed

- A saved GP state restores the physical likelihood variance from the stored training diagonal and the output scale. The training diagonal written back onto the likelihood is unchanged.
- A virtual observation's derivative noise is a physical variance. On a standardized surrogate it is divided by the squared output scale before it is added to the training diagonal, the same conversion the likelihood noise uses. A raw-target fit is unchanged.
- An installed prefix gets one `libminimage.so`. The library rgpot loads beside `librgpot` is the minimage subproject's own build when its headers match rgpot's vendored copy, and `test_install_destinations` fails when two build outputs install to the same path.
- Analytic potentials from rgpot, including Muller-Brown, are compiled with `-ffp-contract=off`, the same pin as the rest of the library. On an x86-64-v3 compiler the previous build fused their multiply-adds, and the outer-iteration trace stayed on the initial barrier.
- Batched preconditioned conjugate gradients treated a column as converged when the residual carried by the recurrence fell under the absolute tolerance, and they kept that solution when an explicit product still missed the tolerance. On an ill conditioned system the recurrence is then far smaller than the product of the operator with the solution. A miss now replaces the residual with that product, resets the search direction, and continues while the budget remains. A column is accepted only when the explicit residual meets the tolerance. The Krylov objective declines a restarted quadrature, and a later solve or variance diagonal refuses a column that is still short of the tolerance.
- Build Anneal test harnesses before timing them. Meson runs both the short and long groups, including the packaging, compile-fail, and documentation tests.
- Build the shared zstd library for manylinux wheels from the vendored Rust crate so the native and Python libraries use the same zstd ABI.
- The PSIS Laplace proposal now uses a lower Cholesky factor L of the inverse hyperparameter Hessian, so L L^T = H^{-1}. Eigen stores H = U^T U, and the previous factor was U^{-T}, whose Gram matrix is (U U^T)^{-1}. Importance weights and random draws therefore used a different covariance whenever the Hessian was correlated. The deterministic axial grid remains on the principal axes of that covariance.
- The R package places R's `NORET` attribute before `static`, so `R CMD INSTALL` compiles `src/gpridge.c` when the compiler defaults to C23 (`[[noreturn]]`), as GCC 15 and R 4.5 do.
- The R package test takes the expected C ABI minor from the loaded library (`abi_version()`, the minor the header compiled into `libgpridge`) and checks that `gpr_constants()` matches it, instead of a hardcoded minor.
- The R registry job installs `texlive-fonts-recommended` with the other manual packages, so `R CMD check --as-cran` can load the Times and Helvetica metrics (`ptmr8t`, `phvr8t`) when it builds the PDF manual.
- The R registry job installs `texlive-latex-recommended`, `texlive-fonts-extra`, and `devscripts`, so `R CMD check --as-cran` can load `xkeyval` and Inconsolata when it builds the PDF manual and can run `checkbashisms`.
- The Rust and C++ Gaussian process wrappers reject a Hessian action whose direction length differs from the query. A longer direction used to succeed, and the product was taken from the leading coordinates only.
- The SONAME copy of librgpot resolves its run path from the copy, not from CppCore. The build-tree copy records the directory that held libcapnp-rpc. The installed file keeps only an `$ORIGIN`-relative run path, so a prefix does not record the build host. The filename remains rgpot's soversion.
- The ZBL and Morse prior means are added back when a posterior mean is predicted for several geometries at once. That prediction now carries the same prior as predicting each geometry on its own.
- The dimer's information floor for near duplicate observations divided the physical noise by the signal coefficient stored in training units, so after output standardization it was wrong by the output scale. It now multiplies the coefficient by the squared output scale, as the band admission floor does. A fit whose output scale is one is unchanged.
- The install smoke test names the Eigen include directory as a system header, so Eigen 3.4's unused variable in the AVX bfloat16 conversion is not an error when the consumer is built with `-Werror` on a compiler that defaults to x86-64-v3.
- The training set resolution floor compared physical noise with the signal coefficient stored in training units. After output standardization that coefficient is not the physical signal, so the floor was wrong by the output scale and near duplicate rows were admitted or refused at the wrong distance. The floor now multiplies the coefficient by the squared output scale. A fit whose output scale is one is unchanged.
- Training row influence is scored in the standardized units of the fitted factor, so the prune gate compares it with the likelihood noise.
- Use the C++20 shared ownership API for dimer rotations so the Python extension builds with libc++ on macOS.
- macOS wheels link readcon-core. The pinned crate declared posix_fallocate, which libSystem does not provide, so the cdylib failed to link on macos-15 and macos-15-intel. The wrap now extends that scratch with set_len on every host that is not Linux.
- macOS wheels link the bundled readcon and rgmin shared libraries so Apple’s linker sees only one Rust static runtime in each library it links.


## 1.0.0 - 2026-11-30

### Security

- Bofill no longer dlopens `librgsaddle`. The library is linked, so a working-directory-relative candidate is never opened, including when the process was started as `bin/gprd` or when `dladdr` reports a relative image name.

### Removed

- Removed the unused spectral median helper from the Python distribution.
- The cluster campaign workflows, job scripts, workflow-manager configuration and measurement sessions under `bench/` and `scripts/` are no longer in the source tree, nor are the tests that checked them. The benchmarks that users and CI run (`benchmarks/`, `bench/gp`, `bench/quantum`, `bench/determinism`, `bench/baselines`, `bench/instanton_gp`, `bench/omp`, `bench/uma`) stay. The Baker PET-MAD baseline table moves to `bench_data/baker/baker_bench.csv` and the UMA charge and spin table to `bench/determinism/uma_baker_birkholz.json`.
- The in-tree dimer rotation (the modified-Newton angle step on an L-BFGS rotation plane) and the in-tree L-BFGS translation are removed, together with `gpr::optim::LBFGS` and the `deltaOrient`, `deltaF` and `F_old` members of `gpr::LBFGSInfo`. The rgmin Rayleigh-Ritz and sphere L-BFGS rotation and the bounded rgmin translation step are the only dimer path, so `Dimer::setUseRgminRotation`, `Dimer::setUseRgminTranslation` and `AtomicDimer::setUseRgminTranslation` are gone. `gprd --dimer-rgmin-translation true` is still accepted; `false` is an error that names the removal. A `Dimer` without a bound translation session takes rgmin's empty-memory step.
- The installed headers no longer ship model potentials: `<gpridge/AnalyticalPotentials.h>` and `<gpridge/TersoffPotential.h>` are removed. The Si-O Tersoff header moved to the test support tree. The Muller-Brown surface behind `gpr_potential_muller_brown` and `gpr_oracle_muller_brown` is now rgpot's built-in model with the same published parameters; the Lennard-Jones and LEPS C entry points keep their in-tree evaluations, whose header is private to the library. The C ABI is unchanged.
- Use spectral-instanton for bead and spectral rate calculations. The Python distribution keeps the instanton Gaussian-process helpers and warns on import. The native instanton and quantum-path interfaces are also marked experimental work in progress. The archived study checkout retains the benchmark drivers and reproduction instructions.
- `PotentialWrapper::from_rpc_client` and the `PotClient` forward declaration: the factory was declared and never defined, so a call failed at link time. The `_core` module no longer declares `Py_MOD_GIL_NOT_USED`, so a free-threaded interpreter turns the GIL back on when it imports it; the module had no synchronisation to back the declaration.
- readcon-core is a required dependency for structure I/O: `-Duse_readcon=false` is a configure error, and the code paths that ran without it are gone. The direct chemfiles reader and writer (`ChemfilesManager`, the `use_chemfiles` build and the chemfiles wrap) are removed; `-Duse_chemfiles=true` is a configure error. readcon-core reads the non-CON formats through `rkr_read_chemfiles_first`; gpridge builds readcon-core with its `chemfiles` cargo feature by default, so a default build still reads them.

### Deprecated

- `AtomicDimer.get_final_force_at_mid_point()` returned the gradient, not a force. Use `get_final_gradient_at_mid_point()`; the old name returns the same values and emits a `DeprecationWarning`. In C++, `AtomicDimer::getFinalForceAtMidPoint()` is `[[deprecated]]` in favour of `getFinalGradientAtMidPoint()`.

### Added

- A `-Dlinalg_backend=kokkos` build now has Kokkos kernels that assemble species-environment covariance blocks over environment data held in the execution memory space (`gpr/covariance_functions/EnvironmentKokkosAssembly.h`). They are internal building blocks and only the test suite calls them: no model, optimizer or public API routes through them yet. The blocks equal the host work items bit for bit, and the pairs run in chunks sized from a scratch-memory budget, so the result does not depend on the chunk size.
- A prior-free marginal-likelihood fit whose first start does not converge restarts once instead of failing, keeping the kernel's prior state across the restart. C ABI 1.15 adds `gpr_model_fit_restarts` to read the restart count, with the C++, Fortran, Python, Rust, R and Julia bindings; after a restart `gpr_model_fit_iterations` and the report's `optimizer_iterations` cover both passes. No struct layout changes.
- Add a "Methods and design decisions" section that records every scalable-GP and numerical technique tried, with its status, switch and measured outcome. Add how-to guides with runnable examples for the covariance operator layer, automatic random features, the atomic inducing posterior, HS-SVD, derivative providers, the noise floor, the C API model lifecycle and the choice of solver by problem size. Add a per-function C API reference.
- Add a generic derivative-provider interface for analytic posterior Hessians and
  finite differences of physical forces, with an opt-in Enzyme toolchain probe.
- Added Spack packaging updates for gpridge (latest tagged release and `develop`, Fortran/Python/rgpot/UMA/Kokkos variants, and seven install tests), updated companion recipes including `ira@2.2.0`, and Spack installation documentation (`docs/orgmode/howto/spack.org`).
- Added `gpr_model_get_noise_floor_report` and `gpr_noise_floor_report_t` (C ABI 1.14, Fortran `NoiseFloorReport` and `GPModel%noise_floor_report`). For a trained exact-kernel HS-SVD MAP model the report gives the likelihood noise plus jitter, the condition-floored noise the trained factor inverts, the certificate gap `eps_K - lambda_min_cert` and the floored noise the variance interval certifies. The C++ wrapper, the Rust safe wrapper, the R and Julia packages and the Python `GaussianProcess` expose the report and the interval.
- Added a public development quick reference, `codemeta.json` generated from `CITATION.cff` via `cffconvert`, build-time `llms.txt` and `llms-full.txt` generation, `robots.txt`, OpenGraph and Twitter card metadata with a `1200x630` social card rendered from `assets/branding/gpridge-saddle-logo.svg`, `schema.org` `SoftwareSourceCode` JSON-LD on the documentation index, and completed package metadata across `pyproject.toml`, Meson/`pkg-config`, `fpm.toml`, `Cargo.toml`, `Project.toml`, and `r/gpridge/DESCRIPTION`.
- Added opt-in BFGS, SR1, and Bofill Hessian estimates from consecutive true
  force evaluations. gprn and gprd can check GP directional curvature, use the
  secant as a quadratic GP mean, and seed band, dimer, and P-RFO curvature. The
  force-call summary always prints the secant counters. All of these paths
  remain off by default.
- Added opt-in rigid-motion nullspace deflation (`use_rigid_null_deflation` / `--gp-rigid-null-deflation` / `setRigidNullDeflation`, default `false`). When enabled, projects each free training geometry's Cartesian gradient block onto its orthonormal rigid-motion complement before dense Cholesky or HS-SVD factorization, reducing the factored order by 6 modes per geometry (5 for linear molecules, 4 for 1D-periodic minimum-image cells, 3 for 2D/3D-periodic minimum-image cells). Closed-form rigid-subspace noise terms reconstruct the posterior mean, posterior variance, and negative log marginal likelihood of that projected factorization. The diagnostic is deflated_exact only when the relative Schur residual (sum_i ||K_i R_i||_F^2 / sigma_i^2) / max(1e-30, ||K_grad||_F) is at most 1e-10, the tolerance at which this reconstruction certifies the undeflated posterior. When the signal-kernel nullspace check passes but that residual is above 1e-10, the diagnostic is deflated_projected and the closed-form terms do not certify that the undeflated posterior mean, variance, and negative log marginal likelihood are unchanged. Deflation activates only with zero frozen atoms in the kernel frame, a complete Cartesian channel layout, uniform per-row gradient noise within each geometry block (checked with a relative tolerance), and a verified signal-kernel nullspace (`||K R||_F` <= 1e-10 * max(1e-30, `||K_grad||_F`), including cross-block checks on incremental Cholesky appends), with deterministic logged diagnostics. Combining `use_rigid_null_deflation = true` with `principled_nugget = true` or running on ScaLAPACK builds is rejected with an explicit error rather than silently ignored. `schema/params.capnp` extends schema version 5, and C ABI 1.22 adds `gpr_model_set_rigid_null_deflation` and `gpr_model_get_rigid_null_deflation` (with matching C++, Fortran, Rust, R, Julia, and Python parity) without changing existing struct layouts.
- Added the thread-local `gpr_neb_request_sidpp` request (C ABI 1.16), with matching C++, Fortran, Python, Rust, Julia, and R bindings, so the next NEB search can select sequential IDPP (`1`) or classic IDPP (`0`) without changing the released `gpr_neb_config_t` layout. SIDPP remains the library default. Every NEB search entry point consumes the request, including a search that argument validation rejects, and the Python `gp_neb` and `run_ocineb`, which take their settings from `GPNEBConfig`, discard it. `gpr_neb_search_periodic` and `gpr_neb_search_periodic_potential` take their initializer from `gpr_periodic_band_config_t::initial` alone, so the request has no effect on them, and `GPR_PERIODIC_BAND_SIDPP` builds the sequential IDPP path. `gpr_neb_request_index_certificate` keeps its ABI 1.6 behaviour: a rejected search leaves it for the next search.
- Bayesian quadrature integrates a Lebesgue box, the uniform probability on that box, and a Gaussian measure. Isotropic Matérn moments in any dimension use a one-dimensional gamma mixture of analytic squared-exponential kernel means. The integral report keeps the historical variance and also returns the raw GP, observation-noise, hyperparameter, and numerical contributions separately.
- Bayesian quadrature training can store an explicit integration box. `gpr_bq_train_bounded_checked` is part of C ABI 1.17, and the C++ model, the RAII wrapper, and the Rust, Python, R, Julia, and Fortran bindings expose the same call. Training without bounds still infers the box from the data extrema.
- C ABI 1.11 adds `gpr_model_train_checked`, `gpr_model_update_checked`, `gpr_model_predict_checked`, `gpr_model_predict_variance_checked`, `gpr_model_predict_full_checked` and `gpr_model_predict_batch_checked`. Each takes the length of every caller buffer and returns `GPR_ERR_INVALID_ARG`, naming the buffer, for one that is too short; no existing declaration or struct layout changes. The `ForceFn` third argument, `gpr_force_fn` and the Fortran `gpr_force_interface` call it `energy_noise_rms`, which is what it always held (a standard deviation, not a variance).
- C ABI 1.13 adds prior-free marginal-likelihood fitting with a selected-parameter report, held-out true-force and closed-form leave-one-out residual calibration through one shared report, and fixed-hyperparameter Cholesky block appends. Buffer-taking calls are extent-checked; no existing declaration or struct layout changes.
- C ABI 1.17 adds heteroscedastic scalar Bayesian quadrature, cumulative integral covariance and seeded joint samples, candidate variance reduction, and leave-one-out z-scores. The in-tree Rust system crate adds an owned safe wrapper with one-dimensional convenience methods.
- C ABI 1.20 adds harmonic (Vineyard) rate prefactors and the batched posterior derivatives they are built on. `gpr_model_mean_hessian_batch` and `gpr_model_mean_hessian_action_batch` return exact posterior-mean Hessians and Hessian-vector products at many points, with rigid invariance residuals and rigid projection behind a flag. `gpr_model_hessian_bilinear_covariance`, `gpr_model_hessian_trace_variance` and `gpr_model_posterior_variance_batch` give the matching probabilistic uncertainty, and `gpr_model_condition_fixed` conditions a model on new oracle rows without a hyperparameter refit; `gpr_model_condition_fixed_hessian` (and optional `hessian` / `hvp` arguments in the language bindings) additionally accepts a user-supplied exact Hessian or Hessian-vector-product callback `gpr_hvp_fn` at the fixed point, validates its shape, finiteness and symmetry before mutating the model (no silent fallback), and uses it in the Vineyard prefactor instead of GP curvature. Each takes a `gpr_derivative_options_t` with energy and length unit tags and a fail-closed support threshold, which returns the new status `GPR_ERR_OUT_OF_SUPPORT`, and fills a `gpr_derivative_report_t`. `gpr_htst_half`, `gpr_htst_half_from_hessian` and `gpr_htst_ln_prefactor` compute ln nu from a minimum half and a saddle half, each from the GP Hessian refined by oracle Hessian actions until ln nu moves less than a tolerance (`GPR_HTST_REFINED`), from the full central-difference Hessian (`GPR_HTST_MEASURED`) or from the GP alone (`GPR_HTST_SURROGATE`). Every NEB search, including local and periodic bands, and `gpr_minimize` report halves for their stationary points through `gpr_neb_result_prefactor` and `gpr_search_prefactor` only after `gpr_request_prefactor` opts in with `enabled = 1`. `NULL` selects the surrogate at no extra oracle call, and a later call selects another mode or turns the halves off. The NEB saddle half reuses the index certificate's measured stencil when one ran. A half that cannot be formed is stored with status `GPR_HTST_UNAVAILABLE`. `gpr_htst_ln_prefactor` returns `GPR_ERR_INVALID_ARG` unless the minimum half has exactly one more real mode than the saddle half. Each half records the `omega_scale` it was computed with, and `gpr_htst_ln_prefactor` returns the new status `GPR_ERR_UNIT_MISMATCH` for two halves whose scales differ. The C++ wrapper, Fortran, Python, R, Julia and Rust bindings expose all of it.
- C ABI 1.23 adds `gpr_fes_t`, a Gaussian-process free-energy surrogate on collective variables, with `gpr_fes_create`, `gpr_fes_destroy`, `gpr_fes_dimension`, `gpr_fes_n_observations`, `gpr_fes_train_checked`, `gpr_fes_predict_batch_checked`, `gpr_fes_noise_from_weights_checked` and `gpr_fes_rate_path_checked`, the size-prefixed `gpr_fes_config_t`, `gpr_fes_rate_config_t` and `gpr_fes_rate_report_t`, and their init functions. It trains on free-energy values with optional gradient observations, each with its own noise variance and a per-row gradient mask, and predicts the mean, its gradient and the latent posterior variance of F. The configured noise and jitter add to the F observations only; gradient components take a separate added variance per collective variable, given to `gpr_fes_create` or derived from the value noise and the spread of the training points along each variable, so a change of unit of one variable leaves the predictions unchanged. `gpr_fes_noise_from_weights_checked` turns relative sample weights into variances inversely proportional to the weight, an approximation that ignores correlation between samples. `gpr_fes_rate_path_checked` estimates an overdamped Kramers-Langer rate across a path: it locates the index-one saddle of the posterior mean by eigenvector following from the highest path point, to a gradient tolerance, and returns `GPR_ERR_NOT_CONVERGED` when no such saddle lies on the path. It takes a diagonal diffusion tensor, one coefficient per collective variable in that variable's unit, and samples F and its Hessians at the reactant and the saddle jointly from the posterior, so the barrier carries the covariance between the two points; it reports means and standard deviations of the barrier, prefactor and rate, and equal-tailed intervals of the barrier and the rate only, and returns `GPR_ERR_UNSUPPORTED` when the mean barrier is not positive or fewer than 90% of the draws have a positive barrier, a positive-definite reactant Hessian and an index-one saddle. The C++ wrapper, Rust, Fortran (`FESSurrogate`), Python (`gpridge.FreeEnergySurrogate`), R and Julia bindings expose it. The squared-exponential kernel is the only one supported.
- C ABI 1.24 adds `gpr_model_predict_hessian_checked` and the Fortran `GPModel%predict_hessian` binding, and `libgpr_engine` exposes checked Hessian, Hessian-action and prediction-support entry points alongside the saddle-quadratic residual prior, phase/learn hints and operation counters.
- C ABI 1.26 adds the scalar surrogate and the parameter search. A `gpr_sgp_t`
  (`gpr_sgp_create`, `gpr_sgp_destroy`, `gpr_sgp_n_observations`,
  `gpr_sgp_set_kernel`, `gpr_sgp_set_mean_basis`,
  `gpr_sgp_set_hyperparameters_checked`, `gpr_sgp_get_hyperparameters_checked`,
  `gpr_sgp_observe_checked`, `gpr_sgp_fit_checked`, `gpr_sgp_predict_checked`)
  observes rows with one noise variance each, fits its hyperparameters by
  marginal likelihood and predicts the mean with the latent or the noisy
  standard deviation. A `gpr_psearch_t` (`gpr_psearch_create`,
  `gpr_psearch_destroy`, `gpr_psearch_set_allowed_values_checked`,
  `gpr_psearch_observe_checked`, `gpr_psearch_propose_checked`,
  `gpr_psearch_best_checked`) proposes batches over linear, logarithmic, integer
  and listed axes, with optional constraint values and a noise-aware incumbent.
  The Python package exposes them as `gpridge.ScalarSurrogate`,
  `gpridge.ParameterSearch` and `gpridge.PsearchAxis`; the C++ wrapper, the
  Fortran module, the Rust crate and the R and Julia packages bind the same
  functions.
- Document every public name in the Python `_core` stub, every exported Julia name, and every exported R function. Wheels are built for CPython 3.11, 3.12 and 3.13, so the Python 3.14 classifier is no longer advertised.
- Exact posterior-mean gradients, Hessian-vector products and Hessians for
  radial (SE, Matérn 3/2, Matérn 5/2) expansions with energy and gradient
  observations, computed by four interchangeable methods (hand-derived,
  derived symbolically in SymPy with common-subexpression elimination,
  hyper-dual and jet forward-mode AutoDiff) behind one interface, with a
  deterministic operation counter. The generated
  coefficients are reproduced by `scripts/codegen/radial_kernel_jets.py`,
  which the test suite checks against the committed header.
- Expose trained Gaussian processes as position-based surfaces, ASE calculators, and native rgpot potentials, with fit and training-data inspection.
- Kokkos GP models retain an owned device factor across posterior queries.
  Combined covariance solves keep their intermediate on the device, and
  variance queries return only the column norms. A native benchmark reports
  operation times and transfer counts for host, stateless, mutable-workspace
  and immutable-factor routes.
- Kokkos dense posterior conditioning keeps its covariance, equilibrated factor,
  coefficients, prediction intermediates and likelihood weights in device memory.
  Native CPU and GPU checks compare the results with independent dense references.
- New tutorials take the C API from a GP model to a GP dimer saddle and the shipped `examples/capi_*.c` programs, run a GP-OIE band from C++ with `gpr::neb::gpNEB`, and explain OCI-NEB with a worked comparison of CI-NEB, GP-OIE and `gpr_ocineb_search`; a how-to covers `gpr_minimize` and `gp_minimize`. The C++ GP-NEB how-to, the R and Julia examples and the native-package install steps now run in the documentation test, the R and Julia ones against the installed prefix through the new `:needs-install` header of `scripts/run_doc_examples.py`. The build options reference lists `enzyme`.
- Precompute 3x3 Cartesian pair-Hessian blocks in `PreparedHssvdHessianVector` (`InverseDistanceDescriptor::computeWeightedHessianPairs`) so repeated HS-SVD posterior mean Hessian-vector and Hessian-block contractions avoid per-direction dense descriptor Hessian allocations, and add prepared analytic mean Hessian operators for `AdditivePairKernel`, `Pullback`, and `Matern52`.
- Production Scheme II CUDA launch sizes can be compared with Kernel Tuner while checking every result against the CPU reference. The GPU and performance guides distinguish oracle offload, matrix products, dense solves and approximate GP inference.
- The C ABI 1.12 adds an extent-checked posterior-mean Hessian action and exposes the GP active-learning kernel-support decision through C and Fortran model calls.
- The C API now exposes the HS-SVD stable-basis posterior solver through
  `gpr_model_set_hssvd_backend` and `gpr_model_get_hssvd_backend`. Both take
  `GPR_HSSVD_BACKEND_DEFAULT` (0, the library HS-SVD default),
  `GPR_HSSVD_BACKEND_HSSVD` (1) and `GPR_HSSVD_BACKEND_CHOLESKY` (2). The
  setter rejects any other value. A zero-initialized `gpr_model_config_t`
  keeps the default. GP-NEB and OCINEB honor the same choice.
- The EasyBuild recipe generator takes `--uma VARIANT` and adds the UMA oracle to a recipe: the engine plugin built against a prebuilt libtorch (`cpu` or a CUDA tag) and Cap'n Proto. `easybuild/uma_dependencies.py` writes the easyconfigs of those two dependencies for the foss/2026.1 generation, whose Python has no torch wheel.
- The EasyBuild recipe installs the saddle library of rgsaddle, `lib/librgsaddle.so`, built from the revision the wrap pins with its C API, and names it in the module as `RGSADDLE_LIBRARY`; the kappa dimer and the converged-saddle check of an installed module load it. A recipe with the UMA oracle also checks that the engine is installed.
- The Lennard-Jones pentamer tutorial includes Python, C++, C and Fortran examples, an energy profile and a two-distance projection. The SciMap guide shows how GPRidge passes search data to ReadCon, ASE, RgPyCrumbs and ChemParsePlot.
- The build writes CycloneDX 1.5, SPDX 2.3 and SPDX 3.0.1 SBOMs, selected with the Meson option `-Dsbom` (`auto` by default, `enabled`, `disabled`). The generator checks licenses with the `license-expression` package; without it `enabled` stops configure and `auto` builds without the SBOM, with a Meson message. They install to `share/gpridge/sbom`, a wheel carries them in `gpridge/sbom`, and the SHA-256 of the CycloneDX document is compiled into `libgpridge`. Every configured Meson subproject is listed, with its version and license read from its own metadata. `gpridge.read_build_info()` returns the verified build inventory next to the runtime component registry.
- The native EasyBuild recipe supports the cuSOLVER backend with a CUDA runtime module and an allocation-local CUDA cache.
- `--potential orca` (TOML `[oracle] potential = "orca"` with `[oracle.parameters.orca]`) runs ORCA through rgpot's ORCACPot and liborcac: GPRidge hands the `PotentialConfig.orca` arm (method, basis, keywords, charge, multiplicity, nprocs, maxcore, timeout) to liborcac, which writes the ORCA input, runs the orca executable and reads the `.engrad` back. Set `ORCAC_LIBRARY` to `liborcac.so`.
- `codemeta.json` records the GPRidge paper (arXiv:2611.20591, doi:10.48550/arXiv.2611.20591) as its `referencePublication`, taken from the `preferred-citation` of `CITATION.cff` by `scripts/gen_codemeta.py`.
- `curvature_mode = nlml_hessian_vector` (`--curvature-mode nlml_hessian_vector`, Cap'n Proto `nlmlHessianVector`) is an opt-in curvature source. rgmin SCG, the length-scale tie screen and the marginal-likelihood stationarity check then take their curvature from the exact Hessian-vector product of the Gaussian negative log marginal likelihood. The optimizer and tie screen add the MAP penalty curvature; the stationarity check uses the unpenalized marginal likelihood. A Student-t process, the residual diagonal correction, a leave-one-out objective, an active HS-SVD Q-form objective and the ScaLAPACK backend have no such product; for them, and for a product that fails during a fit, each site takes the `finite_difference` path (the gradient probe, the tie screen's gradient differences, the stationarity secant), logs it at report level 1 and records it (`RgminScg::hessianVectorFallback`, `GaussianProcessRegression::nlmlHessianVectorFallbacks()`). `exact` stays the default, and `exact` and `finite_difference` run the code they ran before, with the same results. The C ABI does not change.
- `easybuild/generate_easyconfig.py --backend kokkos` renders a recipe for
  the portable Kokkos backend against the `Kokkos` and `Kokkos-Kernels`
  5.1.1 modules of `foss/2026.1`. `--cuda 13.3.0` selects their device
  installation and writes the Meson native file for `nvcc`.
  `easybuild/kokkos_pic.py` derives the position-independent Kokkos
  easyconfigs that recipe depends on. The ScaLAPACK and Kokkos device
  recipes accept `RUNPATH` in EasyBuild's sanity check.
  The device recipe stops before configuring when the Kokkos module has no
  CUDA device, which is what the stock easyconfig installs on EESSI.
  `kokkos_pic.py --cuda-arch` derives a Kokkos easyconfig that enables the
  backend for a named GPU architecture.
- `gp_minimize`, `gp_neb`, `run_ocineb` and `AtomicDimer.set_training_policy` take a training policy. The default is the engine's own decision. The four-argument `gpr::optim::gp_minimize` symbol is unchanged; the policy is a fifth-argument overload. `SizeCapPolicy`, `DistanceDedupPolicy`, `VarianceThresholdPolicy` and `FreezeHyperparametersPolicy` are the four shipped recipes. The C API is unchanged.
- `gpr::bo::ParameterBound` gains `integer`, `allowed_values` and `categorical`.
  `gpr::bo::minimize` rounds candidates to the lattice of such axes inside the
  acquisition, never evaluates a lattice point twice, and stops when a small
  lattice is exhausted. An allowed-values list, such as the divisors of a core
  count, is ordered by position; a categorical list is compared for equality
  through the new categorical flags of `ScaledEuclideanDistance`, which
  `ScalarLikelihoodData` and `ScalarSurrogate` carry as well. `unitToParameter`,
  `parameterToUnit`, `snapUnit`, `isDiscrete` and `validateBound` expose the
  mapping.
- `gpr::bo::ParameterObservation` gains a `constraint` value, feasible at or
  below zero. `gpr::bo::ParameterSearch` fits a second scalar GP to it and
  multiplies expected improvement by the probability of feasibility; before a
  feasible loss exists it proposes by that probability alone. A run without a
  loss is recorded with a non-finite loss and a positive constraint.
  `predictFeasibility()` returns the probability, and
  `probabilityOfFeasibility` and `constrainedExpectedImprovementForMinimum`
  are the scalar formulas. The feasibility model is a regression on the
  constraint value or on -1/+1 labels, not a classification likelihood.
- `gpr::bo::ParameterSearchConfig::noisy_objective` makes the incumbent of
  `gpr::bo::ParameterSearch` the smallest posterior mean at the evaluated
  points instead of the smallest observed loss, the plug-in form of expected
  improvement for a noisy oracle. A single lucky run then does not capture the
  search, an evaluated point can be proposed again as a replicate, and `best()`
  reports the posterior mean.
- `gpr::bo::ParameterSearch` is an ask-and-tell parameter search: `observe`
  records an evaluated parameter vector, with its noise variance when known,
  and `propose(q)` returns up to `q` vectors to evaluate together. The batch is
  built with the constant liar heuristic, with the incumbent as the lie.
  `best()`, `predict()` and `hyperparameters()` read the state.
  `ParameterSearchConfig` gains `radial`, `fit_hyperparameters` and
  `fit_starts` for it.
- `gpr::bo::ScalarGaussianProcess::fit(x, y, noise_variances)` takes one noise
  variance per observation row and adds it to that row's diagonal entry, and
  `fit(x, y, noise_variance)` keeps the shared form. `predict` returns the
  standard deviation of the latent function, and the new `predictObservation`
  adds the noise variance of a new run. `noiseVariance()` and
  `observationNoiseVariances()` read the stored values.
- `gpr::bo::ScalarGaussianProcess::setMeanBasis` sets a mean
  `m(x) = phi(x)^T beta` from caller-supplied basis functions. `fit` estimates
  `beta` by generalized least squares together with the process, and `predict`
  adds the variance term from the uncertainty of `beta`. `meanCoefficients()`
  and `meanCoefficientCovariance()` return the estimate and its covariance. The
  zero mean stays the default, and `setUsePriorMean(true)` is the constant
  basis.
- `gpr::bo::fitScalarHyperparameters` maximizes the log marginal likelihood of
  the scalar GP over one length scale per axis, the signal variance and, when
  the rows carry no noise variance of their own, the noise variance. It runs
  the rgmin L-BFGS solver from several starts inside a box, with the analytic
  gradient of `scalarLogMarginalLikelihood`. The new `gpr::bo::ScalarSurrogate`
  holds a scalar GP whose radial shape (`RadialKind`), hyperparameters and mean
  basis are run-time values, and `optimizeHyperparameters()` fits them.
  `ScalarGaussianProcess::logMarginalLikelihood()` reports the value at the last
  fit.
- `gpr::linalg::kokkosTransferAuditStats()` reports every Kokkos copy the library makes: calls and bytes by direction, the logical host/execution crossings, and the largest single crossing. `resetKokkosTransferAuditStats()` starts a new window. Every library copy goes through one audited wrapper, including the status reads and pair, channel and geometry uploads that used to bypass the counters.
- `gprd` and `gprn` of a Kokkos build close their report with a `Device posterior:` line: the execution space, the fits conditioned on the device and those that fell back to the host factor, factorizations, appends and reuses, the bytes that crossed the host boundary, and any download of the factor or the coefficients.
- `gprn --gp-endpoint-symmetry true` trains the band GP on the symmetry image of every oracle row for a degenerate rearrangement, whose product is the reactant with like atoms relabelled and rigidly moved. IRA finds the relabelling, and the run refuses to start unless the operation carries each endpoint to within `--trust-radius` of the other, or when the frame has fixed atoms or a periodic cell. Only the OIE and AIE modes accept it. The image row is exact for a potential invariant under relabelling like atoms and rigid (including improper) motion, and it never reaches the observation archive. An image within the endpoint residual or the resolution floor of a row is refused, and the run prints the images admitted and refused. In C++ the switch is `GPNEBConfig::symmetry_permutation`; it is empty by default, which leaves the training set unchanged. The C API is unchanged.
- `gprn` and `gprd` load any rgpot engine plugin from configuration alone: `[oracle.plugin]` (`library_path`, `params_path`) or `--potential-library` with the new `--potential-params FILE` hands the file's bytes to the engine unread, so a backend needs no engine table entry. `gprd` now honours `[oracle]` of a TOML `--config` as `gprn` does, with command-line flags taking precedence. The unified schema gains `InputParameters.oraclePlugin` (schema version 4).
- `gprn` takes the per-image IDPP, S-IDPP and inverse-distance S-IDPP seeds from the linked rgsaddle library (C ABI minor 71) and prints `[startup] path_seed engine=rgsaddle`.
- `scripts/gp_environment_types.py --descriptor bonds` types atoms for `--gp-environment-types` by element and bonded neighbourhood, `--hops` bonds deep, with no dependency beyond ASE. On a 78-atom BODIPY rotary motor, where the knn+soap default gives 59 environments and 1724 pair length scales, it gives 10 and 52 at one hop and 24 and 291 at two, and keeps the hydrogens of each methyl in one type. `docs/environment_types.md` describes how the number of pair length scales grows with the types and lists measured counts. The default descriptor is unchanged.
- `scripts/gp_environment_types.py --descriptor decaf` types atoms by their DECAF classes in each endpoint when the anneal Python package provides `decaf_atom_classes`. The cutoff defaults to 3.5 A for it, and `--decaf-radius` sets the leader radius. On the BODIPY motor it gives 10 environments and 52 pair length scales, the partition of `bonds` at one hop. Without anneal the descriptor stops with a message and the other descriptors are unchanged.
- gprn, gprd, and the Python searches can start from a saved GP (`--gp-init`, `--restart`, or `gp=` / `init_data=`). The seed rows are prior data, not oracle calls, and the run records a sha256 of the seed file.

### Developer

- The historical unified fixture layout check and the rest of the parameter tests run on every platform. ([#338](https://github.com/TheochemUI/gpridge/issues/338))
- "Design variance forms the cross covariance in the working type" adds six
  queries in the range of the training design, where the variance is near the
  floored noise and rounding k* to binary64 moves it by about 1e-10 of its
  value. It checks that the binary64 variances of an evaluation with a binary64
  k* differ from the pinned ones for some query, so the pin fails for an
  implementation that rounds k* first under double-double as well as x87; the
  previous queries differed only in the working-type value, which the final
  round-up hid for double-double.
- A static build with OpenMP off no longer inherits `-fopenmp` from rgpot's cell walk or from linkcell's libgomp link. Shared builds keep rgpot's internal OpenMP and still export a consumer dependency without that edge.
- An installed-package benchmark measures complete C++ GP fits, mean predictions and variances on deterministic energy-and-gradient observations, retaining numerical outputs, individual timings and optimizer status for backend comparisons.
- Every code block of the tutorials and how-to pages is run by `scripts/run_doc_examples.py`: shell, Python, C, C++ and Fortran blocks under the meson suite `docs` and pytest, with the checked output stated in the block header. A block that cannot run in CI says why (`:eval no :why`, `:needs-env`, `:needs-bin`), and `docs_example_lint` fails on a block with neither. The docs workflow also runs the reference generators in check mode and a coverage check of the C API symbols against the reference page.
- Secant Hessian seeding is now tested at masses 194, 24 and 1: a measured-step
  seed of a convex mass-weighted quadratic keeps the sign and the measured
  curvature in 2000 deterministic cases, and the whole-Hessian seed that the
  dimer walk uses reproduces the mass-weighted Hessian.
- The benchmark commenter workflow skips pull requests from forks, never runs pull-request code, takes the commit to comment on from the `workflow_run` event instead of the artifact, checks the size of the comparison it posts, and pins its actions by commit.
- The bordered eps_K and certificate-gap tests no longer pin values derived
  again by `tests/gpr/ml/gp/BorderedEpsKReference.h`, which repeated the
  production derivation step by step with the library's own directed-rounding
  helpers and so could not catch an error shared with it. They check bounds
  that follow from the stored kernel alone (`BorderedCertificateEnvelope.h`):
  the gap is at least the assembly error less lambda_min of the kernel's exact
  symmetric part from an 80-digit mpmath spectrum, which soundness requires,
  and at most the resolution of the binary64 eigensolver above it. The Gram
  residual and latent training-row bounds are checked against their formulas
  evaluated in binary128, and the reported gap is checked to be the same at
  every noise level.
- The default pixi environment no longer installs pytest. Meson configures in that environment, and rgpot registers `ipi_driver_ase` when `import pytest` succeeds; ASE is not installed there, so the test exits 5. pytest stays in the python, symbolic and petmad-assets environments. `test_build_sbom` is registered only when this interpreter can import pytest and the other SBOM modules.
- The developer guide documents build and test commands, the repository layout, C API and ABI rules, and the language bindings. `scripts/gen_llms_txt.py --validate` now fails when a prose page linked from `llms.txt` is absent from `llms-full.txt`.
- The exact binary128 oracles of the directed-rounding, Ozaki and training
  product tests order and take magnitudes of `__float128` values from their
  encodings (`tests/support/ExactBinary128.h`) instead of with relational
  operators or `fabsq`. Those operators call the soft-float `__lttf2` family,
  which the Rust staticlibs on the test link line also define, with a 32-bit
  return where libgcc's `CMPtype` is 64-bit on x86-64. Whichever archive the
  linker met first decided the result, so a GCC build could fail 2568
  assertions of "Directed binary64 operations bound every edge case", and the
  Ozaki `absError` could return a negative error that passed every tolerance.
  The test objects no longer reference those symbols.
- The example runner `scripts/run_doc_examples.py` now covers `README.org`, `python/README.org`, `CONTRIBUTING.org`, `schema/readme.org`, the verification notes and the Markdown pages as well as `docs/orgmode`, and runs Rust blocks. A `#+DOC_OUTPUT:` listing before an output block is asserted against what the block before it prints, with numbers compared to the precision they show and placeholders (`<s>`, `<n>`, `<version>`) for machine-dependent values. `--prefix` links the C and Fortran blocks against an installed `gpridge.pc`, `--inventory` and `--coverage` report every block and every uncovered file, and `scripts/ci_docs_tests.sh` (`pixi run -e python docs-tests`) runs the lint, the meson `docs` suite, the installed-library run and the pytest suites. The docstring `Example::` blocks of `gpridge` run under pytest with EMT standing in for the exported model. Stale listings were corrected: the CuH2 example, the dimer observer counts, the `gpridge` parameter error text, the C++ reference ABI number and the missing `wall_clock_limit` and `uncertified_force_stop` rows of the Python termination table.
- The free-threaded GIL probe in `python/tests/test_binding_fixes.py` builds against the nanobind that `subprojects/nanobind.wrap` pins and fails, rather than skips, when it cannot preprocess. The probe used a pip-installed nanobind 3, which sets the module GIL slot inside its compiled library, so it never saw the declaration it checks. `python/tests/test_readcon_script_io.py` imports click at module level and `scripts/run_sanitized_pytest.sh` stops with a message naming the test extra when click is missing, so the script tests are never silently skipped.
- The version update command uses Cog to generate the CITATION.cff version from meson.build and regenerates CodeMeta from that citation.
- `DerivativeProviderTest` gains a mixed-direction anisotropic Hessian-vector-product check. It evaluates a Gaussian well with unequal lengthscales at `x = (3e-5, 0.5)` along `(1, 1)`, both as written and normalised, and compares the finite-difference action with the closed-form Hessian times the direction. The tolerance sums the Richardson term, the force-roundoff floor and a coordinate-rounding term, and the check fails if the action drops the off-diagonal terms. The roundoff floor of the directional-step tests now follows `finiteDifferenceDirectionStep`. `numerics.org` links the test file in-tree instead of an orphaned commit, and the how-to and design note no longer name the reserved ABI minors 1.14 and 1.15. `scripts/check_install_closure.py` is `ruff format` clean and `test_install_closure_comments` is registered only when the interpreter has pytest.
- `gpr/linalg/BackendInterface.h` names the memory and execution spaces, the arithmetic class and thread budget of a linear algebra backend and the distributed kernel provider seam, and `Backend.h` checks that the selected backend provides the whole local operation set. `docs/design/linalg-backend.md` records the inventory of dense linear algebra and the residency plan.
- `scripts/check_c_api_reference.py` now also fails when a C function has no filled row in the function reference or no documentation comment in the header, and runs as the meson tests `docs_c_api_reference` and `docs_c_api_reference_self_test`.
- `scripts/codegen/radial_kernel_jets.py` now runs only under the SymPy release
  it pins (`PINNED_SYMPY_VERSION`, the version `pixi.lock` resolves) and exits 77,
  a Meson skip, under any other version or without SymPy, so
  `test_radial_kernel_jets_codegen` no longer depends on the host's SymPy.
  `test_radial_kernel_jets_sympy_gate` exercises both the pass and the skip path
  without SymPy and fails if the pin and `pixi.lock` disagree.
- `scripts/run_sanitized_pytest.sh` runs `python/tests` against a sanitized build tree, `tests/sanitizers/ubsan.supp` lists the one third-party report with its justification, the sanitizer matrix runs with leak detection on, and the pytest marker `sanitizer_incompatible` separates the two files that cannot run with a preloaded sanitizer runtime. The readcon test helper loads the library with `dlopen` instead of `dlmopen` in a sanitized build, where `dlmopen` crashed the AddressSanitizer runtime. `meson setup` now refuses a sanitized build with `with_ira=true` when the Fortran compiler that builds IRA is not the C++ compiler, because `libira.so` would link a second sanitizer runtime and `gprn` would abort. Pass `-Dwith_ira=false`.
- `test_engine_library_loads` and `test_engine_answers_a_cold_query_from_the_oracle` in `python/tests/test_wheel.py` no longer skip when `GPR_ENGINE_LIBRARY` is unset in an uninstalled tree; the engine library must load.
- `test_install_consumer` builds with a compiler launcher such as `CC='ccache gcc'`: `tests/cinstall/smoke.sh` passes the launcher to CMake as `CMAKE_C_COMPILER_LAUNCHER` and the compiler as `CMAKE_C_COMPILER`, and looks for the C++ compiler's Eigen under the compiler's prefix instead of the launcher's.

### Changed

- Rgpot energy variance is converted to energy-noise RMS. A negative variance
  within 1e-8 of zero, relative to 1 eV^2, is cancellation and becomes zero
  RMS; a more negative variance is an error. GP surfaces validate the moving
  atoms' species and the periodic cell axes. The periodic-cell tolerance is
  scaled by the periodic lattice vectors only, so a
  long vacuum direction does not loosen it. `GaussianProcess.as_rgpot()` is the
  preferred refit-aware construction path; the compatible `RgpotGPSurface(model)`
  constructor remains available. Third-party rgpot callables must now return
  energy variance in tuple slot 3; callables that still return RMS there will
  have its square root applied. `GprMeanPotential` now throws when atomic
  numbers are missing or the box pointer is null. Its C++ object grows by 8 bytes
  (`epoch_base_`, `base_factor_epoch_`), so C++ consumers must rebuild. The C
  ABI is 1.24. This change does not alter it. ([#319](https://github.com/TheochemUI/gpridge/issues/319))
- A device prediction that reads only the mean no longer copies the cross covariance and runs the triangular solve of its variance; the variance is computed when it is first asked for.
- Automatic random-feature selection is opt-in (`rff_features = "auto"`, `--rff-features auto`, or C `gpr_model_set_rff_features(model, -1, fraction)`). The count doubles from 1 up to the twice-overdetermined guard until the held-out random-feature posterior matches the exact GP to a fraction of the 0.0514221 eV/Å force tolerance. The default fraction is the gradient-noise standard deviation over that tolerance, so the approximation cannot move a converged decision outside the band the noise already blurs. The exact validation Gram stays under 256 MiB. A count that misses the tolerance is reported and refused. The default remains off, and C ABI 1.9 adds the two calls without changing an existing struct.
- Builds without an installed Google Benchmark take it from the WrapDB `google-benchmark` wrap, so a toolchain without it (such as EESSI) still configures the tests and benchmarks.
- Inside a tied objective the Kokkos molecular posterior contracts each group of tied length scales once, and an assembly builds its totals without per-type tables, so the memory of a fit no longer grows with the number of environment pair types.
- Rigid endpoint alignment and the aligned RMSD (`aux::kabschAlignProductToReactant`, `aux::calculate_aligned_rmsd` and the endpoint connectivity report's labelled RMSD) are computed by rgmin's `rgmin_rigid_align` instead of three in-tree Kabsch copies. `aux::rigidAlignedRmsd` returns that RMSD directly. Results agree with the previous SVD to rounding.
- The IRC driver steps with rgsaddle (`rgsaddle_irc_create`, `rgsaddle_irc_step`, `rgsaddle_irc_set_direction`, `rgsaddle_irc_set_lengths`) and throws if that runtime is not available. Morokuma keeps a fixed length. MorokumaExtended adapts that length in the library. An older librgsaddle without `rgsaddle_irc_set_lengths` throws and does not fall back to a local stepper.
- The Kokkos molecular posterior assembles its covariance and contracts its hyperparameter gradient over the pairs of each entry's own atoms. A Cartesian slope of an inverse-distance feature is zero for every pair that does not contain its atom, so an entry visited all pairs to add zeros; the squared feature distance of two geometries, which every entry of their block shares, is now computed once. The assembled matrices are unchanged bit for bit.
  The two slope sums of an entry depend on one row and the geometry of the other, and are tabulated once per assembly, so an entry reads them and loops only over the pairs two coordinates of one atom share.
- The Kokkos molecular posterior no longer loops over the pair types in a covariance entry or a gradient term: the per-type sums are totalled once per pair of geometries and per row, and the gradient sums the coefficients of its entries into tables before it meets the per-type sums. A model with hundreds of environment pair types costs what one with a few does, apart from the tables.
- The Python distribution is now named `gpridge` (`pip install gpridge`, https://pypi.org/p/gpridge). The import package is still `gpridge`, and `importlib.metadata.version("gpridge")` gives the installed version.
- The UMA oracle is built through the `with_uma` option of rgpot, against torch alone: the metatensor and metatomic packages are needed only for `use_rgpot_metatomic`. Torch may be a libtorch tree named by `RGPOT_TORCH_ROOT`, and the static OpenBLAS that the build links next to torch is also looked for under `$EBROOTOPENBLAS`, so an EasyBuild toolchain can build the oracle.
- The `hdf5` dependency in `meson.build` now requires HDF5 1.12 or newer, the first release with `H5Fis_accessible`, which `managers/io/H5Dump.cpp` calls. An older HDF5 found through pkg-config now stops configure with a version message instead of failing later in the compile.
- The documentation follows the Diataxis split: getting started, tutorials, how-to guides, reference and explanation. The `gprn` and `gprd` flag tables, the TOML key list and the Fortran module reference are generated from the sources and checked in CI, the C and C++ APIs come from Doxygen, and the Python API comes from autoapi. Install routes state their prerequisites, the quickstart runs on the HCN band, and the pages that described `gprn` flags, GP-NEB options, the C API and the ASE and eOn interfaces were corrected against the sources.
- The documentation is served from https://gpridge.rgoswami.me/. The sitemap, `robots.txt`, package metadata and in-tree links point there, and the published tree carries a `CNAME` file for the custom domain.
- The minimage subproject is pinned to its main branch, which now carries the exact right-angle CON box and the unique-image radius that the engine uses. Its C functions are named with the `minimage_` prefix there, and the engine calls them by those names. The fixes on that branch include evaluating image shifts in their original order.
- The records behind the JCIM figures are no longer in git. `paper/jcim/fetch_records.py` downloads them from the public Hugging Face dataset `TheochemUI/gpridge-paper` at a pinned revision and checks each file against `paper/jcim/records/MANIFEST.sha256`; the figure scripts and the documentation runner call it first. The periodic inputs that the tests read stay in the tree.
- The rgpot pin is develop at 4a5a7321, with rgconf's potential schema and ORCACPot. rgpot's own `use_openmp` switch replaces the consumer OpenMP patches, and the deterministic AOTI export is upstream; `use_openmp` is now passed as true or false.
- The rgpot subproject is pinned to its develop branch with the UMA device check: an oracle asked to evaluate on a GPU refuses a package that was exported for the CPU, and the other way round, and passes the CUDA device index to the runner. Before, a CPU package ran on the CPU whatever device was requested.
- The true-oracle Hessian stencil stays the full Cartesian stencil by default: two gradient calls per coordinate, and a resolution that includes the rigid columns. `--vibrational-stencil vibrational`, and `[band] vibrational_stencil`, displaces only the vibrational directions. One opt-in stencil costs `2(3N - 6)` oracle calls for `N` free atoms, `2(3N - 5)` for a linear molecule and `2(3N - 3)` in a periodic cell. Its resolution is the measured block and can call a borderline mode resolved where the full stencil leaves it unresolved. A lone atom is measured in every coordinate either way. The oracle-stencil JSON records those directions as schema 3, and a stencil along every coordinate stays schema 1.
- Use GPRidge consistently across the Python module, native library, headers, build targets, and language bindings. Python users install and import `gpridge`. Native users link `libgpridge` and find it through the `gpridge` pkg-config or CMake package. The C function symbols and data layouts stay the same.
- `DerivativeProvider::hessian` and `hessianVector` are `noexcept` and accept an optional `std::string* reason` that records why a call failed. Exceptions thrown from force, Hessian-preparation, and Hessian-action callbacks are caught at the provider boundary and reported through that string instead of unwinding into the caller. The standalone finite-difference scale and step helpers also provide non-throwing overloads that reset their output and report invalid options or positions through a reason string. The new `coordinateScales` feature lets finite-difference column steps use `hᵢ = h₀ max(|xᵢ|, scaleᵢ)` with a characteristic scale per coordinate instead of the uniform `coordinateScale`; HVP stencils normalize tiny or huge directions safely and weight each coordinate scale by the normalized direction component. Every provider now rejects a zero or non-finite HVP direction with a reason rather than returning an exact zero or evaluating a callback.
- `Sexpat` now prepares its posterior-mean Hessian and Hessian-vector product in blocked compensated `double` by default, packing fixed-vocabulary training pair features and gradient contractions into L1-sized blocks with TwoSum compensation across pair and training reductions. Extended-precision (`long double`) setup remains available as an explicit `Sexpat::HessianPrecision::LongDouble` (`setHessianPrecision` / `setUseLongDoubleHessian`) option on `Sexpat` and `SexpatCF`, and invalid primitive configurations or precision selections are refused without silent fallback. A zero signal variance yields the exact zero Hessian and action in either precision, whatever the length scales or coefficients, and the `double` preparation throws `std::range_error` when an inverse squared length scale or a gradient-weight contraction is not representable in binary64.
- `gp_minimize` and `gpr_minimize` now share `ActiveLearningSession` with the dimer and NEB drivers: the GP is refitted only when training data changes, `hyperparameter_refits` counts completed `refitGP` passes allowed by any training policy (including passes where objective stationarity holds `theta` and refreshes the full posterior without running SCG), hyperparameter fits are warm-started once initial geometries seed the kernel with the objective-stationarity posterior refresh skip enabled (without advancing seed tracking on policy-declined refits), `max_training_points` (anchoring the newest and best-observed rows) and `fps_history` are honoured during active learning, and exact recorded oracle evaluations are retained so convergence confirmation returns the exact `x_final`/`e_final`/`g_final` evaluation and avoids redundant oracle calls when admissions are declined; a trust exit at a measured point that retention or `max_training_points` removed is admitted again from its record instead of being measured again, and `retain_training_rows` runs once after the initial design and once per outer step. Each outer cycle (bounded by `max_iter`) relaxes the GP surrogate in an inner deterministic L-BFGS (`rgmin`) loop of up to `MinimizationConfig::max_inner_steps` (defaulting to `MinimizationConfig::kDefaultMaxInnerSteps`, `200`, rejecting values `< 1` with `std::invalid_argument`, and exposed for `gpr_minimize` without changing `gpr_minimize_config_t` layout via the thread-local C ABI 1.18 request `gpr_minimize_request_max_inner_steps` (taken by the next `gpr_minimize` call when it starts, so a nested call made from an oracle callback does not inherit it and a request made in a callback survives the outer return) with matching C++, Fortran, Python, Rust, R, and Julia bindings, also exported from `gpridge`) steps inside the trust region with `max_move` and `trust_radius` applied per atom, checking the whole step against the union of the training rows' trust balls (so a step that crosses the gap between two disjoint balls and ends inside one is truncated where it first leaves the union) and truncating the crossing to that point, resetting the L-BFGS history whenever the surrogate changes or a trial is abandoned, never forming an L-BFGS curvature pair between a surrogate gradient and a held exact gradient, stopping without committing an unmeasured iterate when a training policy declines a `TrustExit` oracle evaluation or when the surrogate posterior is non-finite, and initializing the best-observed state from the lowest-energy initial measurement whose energy and gradient are finite, whether or not a training policy admits that row into the training set. `MinimizationResult::total_iterations` (and Python `MinimizationResult.total_iterations` and `PolicyState.iteration` / `SearchState::iteration` across both oracle and hyperparameter-retraining hooks during minimization) now counts inner surrogate steps taken across outer cycles rather than outer cycles.
- `gpr_neb_search` and `gpr_neb_search_potential` now run the default GP modes (`GPR_NEB_GP_OIE` and `GPR_NEB_GP_AIE`) when the coordinate length is three times an atom count, which is what `gpr_neb_config_defaults` asks for. Every atom moves and the model is the gprn NEB default. `gpr_neb_search_potential` gives each element its own atom type, in order of first appearance, as gprn does; `gpr_neb_search` has no atomic numbers and uses one type. A length that is not a multiple of three is still `GPR_ERR_INVALID_ARG`. To request model-free behaviour, set `config.mode` to `GPR_NEB_STANDARD`, `GPR_NEB_AIE`, or `GPR_NEB_OIE` before calling either entry point.
- `gprn` keeps its band in the readcon output and writes `--output` as a GP trace. The first frame of `--write-con` (and of its `.corpus`) carries the run summary under `neb_summary`: forward and reverse barrier, the oracle-call breakdown, convergence and its status, and the maximum-energy image. `--output` holds a small per-outer GP trace by default (root `schema` attribute `gprn-gp-trace/2`): the band energies, measured mask, NEB force norms, acquisition variance, hyperparameters and oracle-call count the loop already holds, at no extra posterior evaluation. `--trace-band-history true` adds the global posterior snapshot (`global_gp`) per outer iteration, `--gp-trace false` turns the trace off, and with neither a trace nor `--full-h5` no HDF5 file is written. It no longer repeats the band or the training set, which are in `--write-con` and the observation archive. `--full-h5 true` writes the whole band to `--output` in the shared NEB band layout (`schema` `neb-band/1`): `/path`, `/metadata` with atomic numbers and cell, 2-D `/training`, `/summary` and `/trace`, rows as whole structures.
- rgmin is a required dependency. `-Duse_rgmin=disabled` is a configure error. GP hyperparameter SCG and L-BFGS, dimer steps, and the L-BFGS two-loop go through rgmin. The in-tree SCG and L-BFGS solvers are removed. A curvature pair that `rgmin_lbfgs_pairs_push_rho` declines is omitted.
- rgsaddle is a required dependency. The build cargo-builds the pinned wrap and links `librgsaddle.so`; configure fails when that library cannot be built. Path seeds go through the linked library, and the local IDPP routines are gone. `--rgsaddle-library` and `RGSADDLE_LIBRARY` select the index test. The band engine, the min-mode dimer and the kappa dimer stay opt-in.

### Fixed

- A failed variance check on an engine evaluation, an rgpot potential, or a GP mean surface leaves the caller's forces, energies, energy noise, and force noise unchanged. A means-only batch, including a callable rgpot batch, checks every image before it writes any caller buffer. An eOn GP callback rejects a non-finite raw energy variance, or one below -1e-8, before it writes forces, energies, variances, or the surface epoch; a smaller negative value stays on that raw slot. An rgpot force-noise RMS must be finite and non-negative, or nothing is written. An engine evaluation, whether one system or a batch, an rgpot native batch, a callable means-only batch, and the per-image uncertainty walk reject a non-positive atom count before any call. A null energy pointer on the native batch, and a null energy or force pointer on the callable means-only batch, are left unwritten. An engine batch copies the shared box once per system only when that pointer is non-null, and otherwise passes no cell. A composed geometry and energy-uncertainty pair writes the caller's energy noise only after the uncertainty source returns. ([#319](https://github.com/TheochemUI/gpridge/issues/319))
- The historical unified Cap'n Proto fixture now has a reproducibility check, uses an atomic same-directory replacement, rejects unsupported schema commit arguments, and pins both historical and current root layouts exactly. Documentation sessions also defer post-processing when their native producer is unavailable. ([#338](https://github.com/TheochemUI/gpridge/issues/338))
- Publish the Student-t hyperprior defaults (`prior_mu = 0`, `prior_nu = 20`,
  `prior_s2 = 1`) consistently across `InputParameters`,
  `applyCanonicalReadconDimerDefaults`, `applyGprdDimerDefaults`,
  `default_parameters()`, `canonical_dimer_parameters()`, the Cap'n Proto
  schemas (`schema/gprd_params.capnp` and `schema/params.capnp` via a
  wire-compatible struct-pointer default on `GprModel.prior`), and the
  TOML-to-Cap'n Proto converters (`schema/gen_capnp_params.py` and
  `scripts/prepare_petmad_assets.py`).
  `GaussianProcessRegression::initialize()` copies this initial triple onto
  the Student-t magnitude, Gaussian length-scale, and log-normal priors, after
  which data-bearing `setHyperparameters()` assigns separate scales
  (`target_variance` for Student-t `s2` and `seed_length_scale_^2` for
  Gaussian `s2`). `initialize()`, `setHyperparameters()` on classic profiles,
  and the prior densities (`PriorSqrtt`, `PriorT`, `PriorGaussian`,
  `PriorLogNormal`) now reject non-positive or non-finite prior scales instead
  of dividing by zero; refits whose marginal likelihood is non-finite at the
  input hyperparameters now fail explicitly, increment
  `nonfiniteMarginalLikelihoodRejections()`, and report `"non-finite marginal
  likelihood"` as the stop reason. A dimer search now checks its L-BFGS
  hyperparameter recovery: when the recovered point does not lower the MAP
  objective by more than an absolute 1e-3, the earlier SCG point is restored,
  the fit reports failure, and its stop reason is `"restored scg point"`; the
  setting a caller had before `execute()` is put back afterwards. The Cap'n
  Proto `schemaVersion` is now 5: a version 5 message that omits `gpr.prior`
  reads as the published defaults, while a version 4 message (the
  `oraclePlugin` revision), any older message, or a legacy `gprd_params`
  message that omits it keeps reading as zeros, which `initialize()` rejects
  by name. Version 5 also adds `NebParams.vibrationalStencil` and
  `DimerParams.vibrationalStencil`. `currentSchemaVersion` is the one line
  that sets this threshold. ([#342](https://github.com/TheochemUI/gpridge/issues/342))
- Posterior covariances are accepted as rounding only inside a unit-scale backward-error bound, so a correlation entry larger than one no longer widens that allowance. Distributed Schur conditioning sums its residual with an exact cross-rank accumulator, and a resident Kokkos factor download is included in the transfer count. An empty resident factor's Schur error is documented to return machine epsilon. ([#346](https://github.com/TheochemUI/gpridge/issues/346))
- Fixed R callback re-entrancy and validation of callback status values. ([#391](https://github.com/TheochemUI/gpridge/issues/391))
- The Eigen thread guard shared by the dense factor and the atomic inducing posterior is now one mutex-protected scope: concurrent fits no longer race on Eigen's global thread count, nested scopes keep one thread until the outermost scope exits, and the previous count is restored when a scope unwinds. The guard's state is never destroyed, so a static destructor that runs late can still use it, its symbols stay hidden in `libgpridge`, and `AtomicInducingPosterior::fit` and `evaluate` no longer hold it across an MPI collective. The learned-noise gradient takes its trace from the same guarded factor as the covariance derivatives, so prior-free Eigen fits use the explicit inverse and an HS-SVD Q-form evaluation never reads a stale dense factor, and the Krylov gradient passes no factor. ([#392](https://github.com/TheochemUI/gpridge/issues/392))
- An R error during construction of a callback-backed potential leaked the C potential and its callback, and successful construction looped when the unwind continuation was not C NULL. Construction now returns the potential, and an unwind frees both. ([#395](https://github.com/TheochemUI/gpridge/issues/395))
- The SPDX 3.0.1 document's `element` list no longer contains the document. SPDX 3 forbids an element of type SpdxDocument in `element` and in `rootElement`; the document is the collection, and `rootElement` stays the root package. ([#409](https://github.com/TheochemUI/gpridge/issues/409))
- The linkcell OpenMP patch now applies in source-distribution and wheel builds, so a packed wrap checkout still configures `linkcell:use_openmp`. ([#428](https://github.com/TheochemUI/gpridge/issues/428))
- `band.lbfgs.newton_agreement` rejects a negative or non-finite value. Zero still leaves the curvature cap at the configured band trust, and a positive value is kept. ([#438](https://github.com/TheochemUI/gpridge/issues/438))
- A CUDA build against a Kokkos installation that also enables OpenMP compiles its device translation units with OpenMP and links the runtime. Kokkos refused them with `You enabled Kokkos OpenMP support without enabling OpenMP in the compiler`.
- A GP arc-tail model that implements `prepareHessian` but returns no action
  now fails the search curvature instead of differencing predicted gradients.
  Models that do not implement `prepareHessian` still use that difference.
- A GP-NEB band that the force-stop index certificate resumes now continues on the rows its search measured. Without a caller session each pass of `gpNEB` built an empty model: the resumed band measured both endpoints again and fitted three rows, the two tied endpoint minima and the stepped image, so the hyperprior alone set its length scale and signal variance. With the signal-variance prior floored, the escape case of `test_vibrational_index_path` left the reaction axis on its first resumed relaxation and stopped at its outer budget after 330 oracle calls, or converged by chance after 313 calls and 14 s. `gpNEB` now runs every pass of a GP-mode search that requests the certificate on one session, its own when the caller passes none, as OCI-NEB does: the endpoints are measured once and the case converges in 292 oracle calls, the OCI-NEB count, under OpenBLAS 0.3.26 and 0.3.33 alike.
- A GP-NEB recovery-growth observation is retained at most once per outer step and counts as one oracle draw. The acquisition batch admits the measured row and the outer step retains it, and an accepted recovery trial admitted the same row again. That asked the training policy a second time, archived the row twice, and merged it into itself, which raised its multiplicity and the training revision. The accepted trial now only records the row's current-chain certificate when the training set still holds it, with or without a policy. A row that retention dropped is admitted again without a second archive entry, the policy is not asked again, and the session revision is marked as retained so the closing refit does not ask either. The C API is unchanged.
- A GP-OIE band is no longer recalled to an earlier, lower climb when its climbing image carries an oracle energy at its present geometry. The recall rule guards against a barrier that only the surrogate reports; applied to a measured barrier it returned the band to an early corner-cutting climb after each measured step toward the saddle. At four ranks with two threads the Baker set takes 1089 oracle calls in place of 1130.
- A Kokkos build accepts Kokkos Kernels 5.1 with cuBLAS or rocBLAS enabled. That release does not export the `KokkosKernels_TPLS` CMake variable the build read, so configuration stopped with `requires KokkosKernels_ENABLE_TPL_CUBLAS=ON`; the build now also reads the installed configuration header.
- A band with no finite interior energy reports quiet NaN forward and reverse barriers. The missing saddle used to be read as image -1.
- A binary configuration is read as `gprd_params.capnp` dimer input only when its root has the size of a `gprd_params.capnp` revision: 6 data words and 10 pointers, 6 and 14, 7 and 14, or 7 and 15. A root between those sizes, such as 7 data words and 10 pointers, came from no writer and is now refused, with its size in the message. Before, such a root was decoded as dimer input.
- A binary configuration is read as `gprd_params.capnp` dimer input or as a `params.capnp` message only when its root has a size that some revision of that schema wrote. A larger `params.capnp` root, from a newer writer, still reaches the schema version check. Any other root is refused with its size in the message. Before, a root from the `gprd_params.capnp` revision that numbered `pruning` @13 was decoded with the current field numbers.
- A build with `use_openmp=true` now gives the bits of a serial build for the triangular solves of a vector. The OpenMP solve sent a vector through Eigen's blocked matrix kernel, where a serial build runs the matrix-vector sweep, and the two round differently, so the OCINEB bands of `test_capi_gp_neb` and `test_fortran_gp_neb` took 53 oracle calls in an OpenMP build and 50 in a serial one. The Cholesky factor, the matrix solves and the inverse already matched. `test_team_kernel_threads` now checks every dense factor operation against the serial Eigen expression.
- A certified dimer force stop reports the curvature that the stencil measures along the dimer direction, including when the starting geometry already meets the force tolerance.
- A charted Sexpat gradient that is not given a covariance factor now factors the training covariance itself. Under CHOLMOD the missing factor used to leave the trace term at zero.
- A classic `gpr_neb_search` on coordinates that are not a whole number of atoms, such as a two-dimensional surface, no longer fails when `gpr_request_prefactor` has opted in. The search runs without halves, the result holds none and `gpr_neb_result_prefactor` returns `GPR_ERR_UNSUPPORTED`, as the Python `gp_neb` does.
- A climbing-image walk that has stopped above the force tolerance keeps its dimer handoff until the dimer is leased. A fixed-point grant is no longer dropped while the information gate is still waiting for training growth. The harmonic GP-NEB prefactor search records 18 oracle calls where it recorded 17, because the curvature cap shortens one saturated step and that step takes one more true-force evaluation.
- A dimer force stop counts as converged only after a Cartesian index stencil at the stopped midpoint measures exactly one negative mode. This uses the existing certificate and its default stencil step. A stop that is not certified, such as the zero-force plateau of a Cu2 EMT dimer beyond the cutoff, ends unconverged with the new stop reason `uncertified_force_stop` (`GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP`, C ABI 1.10). The stencil's calls are reported as `n_certificate_calls`, and `GPDimer.oracle_calls` includes them. `gpr_dimer_report_t.certificate_step = 0` now selects the library step. OCI-NEB keeps its band certificate. gprd without `--force-stop-certificate` now runs the dimer's own stencil and prints `Converged: no` for an uncertified force stop; with the flag or `--oracle-stencil`, gprd's certificate decides and `Converged:` reports that certificate. The dimer's `max_oracle_calls` is checked before every oracle call and is never exceeded. A search stopped by the budget reports the best midpoint it measured.
- A driver that opens a torch engine also loads `libtorch.so` from beside the engine's `libtorch_cpu`. The compiled model of an oracle package needs it, the engine may not link it, and a model whose own run path names its export environment does not search the driver's run paths, so an installed module stopped at its first oracle evaluation with `libtorch.so: cannot open shared object file`.
- A force-stop index certificate that stepped the climbing image along a negative mode reported the force of the geometry it left; a band now resumes from the stepped image when its measured force is above the tolerance, and the certificate calls of earlier passes stay in the result.
- A hyperparameter gradient asked for without a covariance factor, an inverse or a trace estimator now throws `std::logic_error` instead of contracting an empty inverse. Under the CHOLMOD backend, which never forms the inverse, that read out of bounds and crashed or returned a wrong trace.
- A measured-step secant seed of a mass-weighted Hessian now projects onto the
  mass-weighted steps M^1/2 s instead of the Cartesian steps. The two agree only
  when every mass is equal.
- A null argument to the LJ, Muller-Brown or LEPS oracle adapter writes a non-finite energy and returns, which is the failure signal the searches already understand.
- A prepared posterior-mean Hessian that returns no action, or whose action
  returns false, is no longer replaced by a Cartesian difference of predicted
  gradients. A kernel that does not implement an analytic Hessian is not a
  prepared contraction, and its mean still uses that difference.
- A recipe whose UMA oracle takes torch from a PyTorch module now records torch's library directory as a run path of every program it links. The compiled model of an oracle package needs `libtorch.so`, which the engine does not keep as a dependency, and the drivers stopped with `libtorch.so: cannot open shared object file` at the first evaluation.
- A secant curvature seed that cannot be formed is now a typed refusal, not a
  throw: with no accepted pair, no usable current direction or no resolved
  negative curvature, the dimer, the climbing-image controller and the GPNEB band
  keep their current direction and say why. The seed direction is the lowest
  resolved Ritz mode of the approximate Hessian on the measured-step span, so
  unmeasured Bofill or SR1 curvature cannot supply a mode. The resolution
  criteria are unitless, and a seed that is used is scaled to the current length
  once.
- A seeded dimer that refits its hyperparameters on its own search footprint
  no longer moves the length scales those rows do not resolve. The rows of a
  footprint can lie a few thousandths of an angstrom apart; fitting a length
  scale on them moved it by an order of magnitude on the priors alone, and
  the surrogate's curvature at the search became the prior mean's (a
  saddle search on a ZBL prior went from one negative mode to more than one
  hundred and stopped converging). A length scale now moves only when the fit
  rows' inverse-distance features of its pair type span at least one length
  scale.
- A stalled SCG step is remembered for one objective, including output normalization, the ZBL prior mean, and which length-scale ties are released, so a later fit on a different objective retries SCG. The reported iteration count includes the SCG steps that preceded an L-BFGS fallback.
- A static rgpot (`-Drgpot:default_library=static`) links beside rgmin again: the pair-list object keeps its Rust standard library and compiler builtins local, so `libgpridge` no longer fails with multiple definitions of `std_detect::detect::cache::CACHE` and the rest of the Rust runtime. Only the four `rgpot_fast_*` entry points stay global.
- A sum or conditioned kernel now prepares a mean Hessian only when every kernel
  inside it has a preparation of its own. A composition that contains a kernel
  without an analytic Hessian, such as the Matern 5/2 kernel or a correction with
  no Hessian, goes back to the posterior's probe and finite-difference fallback
  instead of refusing the Hessian. A sum with a chart whose curvature is refused
  still refuses, through the probe.
- A surrogate step of the GP band is no longer rewound when its force error is within what a calibrated posterior produces. The cut was the mean of that distribution, which half of all calibrated steps exceed; it is now the upper 95% point for the number of force components (2.09 at 6 components, 1.52 at 24, 1.16 at 234). On a 78-atom band the old cut rewound a step whose squared error was 1.006 times the predicted variance.
- Added `gpr_model_predict_energy_variance_interval` and its extent-checked
  variant (C ABI 1.14, Fortran `GPR_C_ABI_MINOR = 14`) backed by
  `StableBasisND::noisyBorderedVarianceIntervals`, returning two-sided
  outward-rounded variational/residual enclosures `[lower, upper]` for the
  HS-SVD MAP energy variance when `M = K + sigma2 I` is certified positive
  definite (`mu_min = sigma2 + lambda_min_cert - eps_K > 0`). Only exact-kernel
  factorizations are supported; other paths return `GPR_ERR_UNSUPPORTED`, while
  failure to certify `M` returns `GPR_ERR_CHOLESKY`. The noise is the model's
  likelihood variance plus jitter floored by the condition floor the trained
  mean, log-determinant and LOO routes use, so a noise below that floor, such as
  the exact 0 of an analytic oracle, is the posterior the model trained on.
  Both endpoints are that posterior: the noise is not replaced by a larger
  certificate noise, which would invalidate the lower endpoint. Where `long
  double` is binary64 the factor runs in double-double arithmetic; a platform
  without IEEE binary64 reports `certified = 0`. The variance interval clamps
  a negative lower endpoint to zero when the upper endpoint is nonnegative, and
  refuses the interval when the upper endpoint is negative.
  `BorderedSchurSign::PreserveSigned` opts into the signed Schur value.
  Posterior covariance paths keep their computed signed roundoff.
- Added opt-in stable posterior variances, enabled with
  `--stable-posterior-variance` on `gprd` and `gprn` or with
  `[uncertainty] stable_posterior_variance = true` (Cap'n Proto field
  `Uncertainty.stablePosteriorVariance`, schema version 6). Dense Cholesky
  energy, derivative, and directional variances use the bordered Cholesky
  pivot reduced in one exact sum. HS-SVD variances, joint covariances, and
  linear actions use nonnegative eigenmode sums at a variance noise floor of
  `eps * s2_max`, which does not grow with the number of training observations.
  A stable variance below zero by at most four signal ulps is clamped to zero;
  a larger negative value, a NaN or infinity, or a stable reduction that cannot
  run raises `StableVarianceError` instead of reporting the prior or an
  infinite variance. Default behaviour is unchanged when the option is off.
- An IRC branch no longer stops when the launch step's first sample is already inside the force tolerance. That sample is the kick, and the walk continues.
- An IRC step that reaches the force tolerance records the geometry rgsaddle accepted, so a path ends at the minimum rather than at the sample the step started from.
- An R or Julia callback error is now reported as `GPR_ERR_ORACLE` whatever status the library returned or left as its last status afterwards. The R binding reported `gpr_last_status()` and the Julia band searches read it, so a callback that failed after another gpridge call had been refused (`GPR_ERR_INVALID_ARG`) surfaced as that status on the Gaussian-process band, oCI-NEB and potential searches. The R binding now records the failure through one helper where the callback error is caught, for the oracle, force and force-with-uncertainty callbacks; the Julia `_throw_callback_error` always throws `GPR_ERR_ORACLE`. The Python binding already raises `OracleError` before it reads the last status. The C ABI does not change.
- An exact posterior-mean Hessian refusal belongs to the call that raised it. A second direction, a reentered action, and a second model each keep their own answer, and a generic miss still falls through to the stencil.
- An image's local training set keeps its selected rows ahead of any archived
  neighbours, so a row the image is oracled at and a row removed from the global
  set both bind to the right local row. Before, a row added behind an archived
  neighbour was overwritten onto that neighbour by the next repeated draw, and
  a gprn search with the secant quadratic mean and curvature seed under MMF
  stopped with "duplicate channel for a geometry" at outer iteration 26.
- An installed GPRidge built with the UMA or metatomic oracle now has its engine, `libuma_engine.so` or `libmetatomic_engine.so`, in its library directory, where the drivers load it by name; rgpot builds them in a tree a subproject does not install. Every engine the install script copies drops the run path entries that point into the build or source tree and finds what it needs beside it.
- An installed prefix now carries minimage's headers, library and pkg-config file, because the public C++ headers include `<minimage.h>`. `gpridge.pc` names that library when the wrap is used, and requires the system package when minimage comes from pkg-config.
- BFGS calls `rgmin_bfgs_hessian_update`. The library returns
  `RGMIN_HESSIAN_UPDATE_SKIPPED` when `y·s` or `|sᵀ B s|` does not clear the
  absolute 1e-12 floor, and that skip does not move the reference. A repeated
  relation can still be accepted when a pair is already stored, the residual
  is inside the relative resolution, and `y·s` is positive, without calling
  the library. Callers compare the status name. The rgmin minor floor stays
  43 until Saddle tags the minor that adds the export, and the pin check must
  require that minor once the tag exists. `has_header_symbol` is the gate
  until then.
- Band influence, the score adaptive and budget pruning use, is the worst posterior shift over the energy and every Cartesian force at the band. A row that leaves the energy profile untouched and still moves a force stays in the training set.
- Bayesian model averaging (`calculatePotentialBMA`, `calculateVarianceBMA`) no longer corrupts the heap in an OpenMP build: the grid fit ran the kernel builder on every thread at once, and each call rewrote the shared length scale, `sigma2` and the covariance function's distance scratch, which AddressSanitizer reported as heap-use-after-free and double free at `OMP_NUM_THREADS=4`. Grid points now build their matrices one at a time; the eigendecompositions still run in parallel.
- Bayesian quadrature: a covariance that does not factor returns `GPR_ERR_CHOLESKY` again instead of `GPR_ERR_OPTIMIZER`; a refused `gpr_bq_set_extra_sigma2` leaves the stored value and the posterior unchanged; one unbounded observation fits in the Map, TpMarginal and Marginalized modes; an ARD marginalized fit reports its own optimizer iterations; an asymmetric Gaussian measure covariance is refused with `GPR_ERR_INVALID_ARG`; `gpr_bq_fit_hyperparameters_checked` no longer turns `std::bad_alloc` and `std::length_error` into `GPR_ERR_OPTIMIZER`; the cumulative outputs are indexed without `int` overflow; the C++ wrapper passes `NULL` for an emptied vector; the Julia wrappers keep the handle owner alive across each call; `gpr::bo::ScalarGaussianProcess`, which `gpr::bo::minimize` uses, keeps its zero prior mean, and the profiled constant mean is an opt-in through `setUsePriorMean(true)`; the C API reference, the C header and the R and Rust wrappers say that a `gpr_bq_*` call that builds a posterior returns `GPR_ERR_CHOLESKY` when the covariance does not factor and `GPR_ERR_OPTIMIZER` when hyperparameter inference fails.
- Build SBOM SPDX documents follow SPDX 2.3 more closely: every license and copyright field is written, NOASSERTION where unknown, and the root's copyrightText comes from the project license file. Packages state filesAnalyzed, with a packageVerificationCode for the artifact they contain, and files carry SHA-1. A package contains only its own artifact and depends on the other libraries it links; CycloneDX lists a linked library that no component owns as a file component in dependsOn, and a manifest component keeps the link edges of the Meson dependency it replaces. A curated license is licenseConcluded rather than licenseDeclared, combined license headers keep their parentheses, the root license is the one project() declares, and an expression that is not a valid SPDX expression stops generation. SPDX 2.3 and SPDX 3 carry the build provenance that CycloneDX records as properties. The document namespace and SPDX 3 element identifiers change with SOURCE_DATE_EPOCH and every other recorded input. The source-tree digest covers file kind and the executable bit, and it is recorded as an annotation and the gpridge:source-tree-sha256 property instead of a package checksum. Only allowlisted build options are published, and a secret-named value is withheld. No document names a host path: the build and source roots and the home directory become /build, /source and /home/<user>, including a path glued to a compiler flag or joined with commas, and any other absolute path outside the system directories keeps only its file name. IRA's license is the SPDX expression GPL-3.0-or-later AND Apache-2.0 on a default build, with the drivers left enabled. The recipe SBOM is installed only when do_install is set. A combined -Wl,-Bstatic,-lfoo,-Bdynamic,-lbar group resolves each library in the link mode that precedes it, and the SBOM depfile resolves -fopenmp with the recorded compiler's runtime. SBOM schema checks read the vendored CycloneDX and SPDX schemas. A source distribution does not ship the digest header under share/gpridge/sbom. The anneal static archive is sealed with deterministic ar headers in the build tree, and the pin's generated C header is written beside the build root, so the wrap checkout stays unmodified and two builds share one CycloneDX document. Cargo runs with the cargo and rustc of the Rust compiler Meson found, never another cargo on PATH or a compiler a crate's rust-toolchain.toml selects. The C ABI minor in the pkg-config and CMake package files is the meson variable, so it stays with the header.
- Builds with rgpot RPC support compile with Clang and Cap’n Proto. The factory keeps serialized configuration in the word-aligned array returned by Cap’n Proto and passes its byte view to the potential engines.
- Canonical posterior factors, weights, predictions, optimizer contractions, and fixed-tile kernels now produce the same bits across x86-64-v2, x86-64-v3, and native SIMD baselines while preserving the scalar GEBP arithmetic and parallel rank and thread paths.
- Classic potential-backed NEB searches now retain requested harmonic prefactor
  halves, and refined prefactor uncertainty avoids quadratic covariance storage.
- Conditioning an active posterior no longer evaluates chart curvature.
  The Hessian-vector probe runs only when a Hessian is requested, so a
  collinear valence angle does not throw while predicting an energy or a
  force. A chart that does not provide directionalJacobian makes that
  product refuse instead of differencing the Jacobian.
- Deterministic rank/thread tests now select the reproducible ScaLAPACK factorization, vendored SLATE patches can be applied repeatedly, and the runtime-path gate accepts resolved non-conda library prefixes without requiring an unused OpenBLAS dependency.
- Directed binary64 addition now orders operands before recovering the rounding
  error near overflow, and the double-double variance-scale enclosure retains
  positive normal binary64 squares at the bottom of that range.
- Documentation shell examples use the Python interpreter selected by `--python`, including its virtual environment. Example subprocesses release their pipe handles when a page finishes.
- Every C API `*_destroy` function (`gpr_atoms_destroy`, `gpr_model_destroy`, `gpr_potential_destroy`, `gpr_neb_result_destroy`, and `gpr_bq_destroy`) and every `NULL`-handle accessor (`usable_or_null`) now clears stale non-oracle `gpr_last_status()` and `gpr_last_error()` state to `GPR_SUCCESS`, while all destroy cleanup paths preserve a pending `GPR_ERR_ORACLE` status and message, `gpr_neb_search` / `gpr_neb_search_potential` preserve non-success status across internal `atoms` cleanup, and successful live-handle accessors leave any existing thread-local error state intact. This status-clearing behavior is a contract fix in ABI 1.17 without a minor version bump. `loadAtomsConfigurationFromFrame` now rejects out-of-range `atomic_number` and `atom_id` values in `.con` frames instead of silently narrowing them. `check_gp_neb_args` checks `3 * n_atoms_total` overflow and negative or mismatched `n_coords` before mapping coordinate buffers in `run_c_gp_neb`. `live_handles()` allocates the handle-tracking table on the heap so callbacks and `atexit` handlers running during process teardown do not access a destroyed static table.
- Failed documentation examples print bounded tails of redirected logs before their temporary directories are removed.
- Fixed Bayesian quadrature C API, Julia binding, and GP output-scale follow-ups:

  - Documented `GPR_ERR_UNSUPPORTED` on `gpr_bq_create`, `gpr_bq_reset`,
    `gpr_bq_integrate_measure_checked`, and `gpr_bq_integrate_uncertainty_checked`
    in `gpridge_c.h` and the C binding reference.
  - Checked handle liveness and trained state before null output pointers in
    `gpr_bq_integrate_checked`, `gpr_bq_integrate_measure_checked`, and
    `gpr_bq_integrate_uncertainty_checked`, and reported the public entry point
    name in `gpr_last_error()`.
  - Stopped `BayesianQuadratureModel::setLengthscales` and `setSignalVariance`
    from overwriting the configured hyperparameter mode with `Fixed`.
  - Resolved `libgpridge` at runtime in `GPRidge.__init__()` so precompiled
    Julia caches relocate across library paths.
  - Linked `dl` into the `fake_engine` test shared library and removed the
    duplicate C ABI 1.17 entry from the released `CHANGELOG.md` section.
  - Rejected non-finite or non-positive output scales and calibration factors in
    `scaleTrainingVarianceToPhysical`, rejected non-convertible output scales
    (including underflow and overflow) in posterior covariance scaling
    consistently with `tryBorderedNoiseReport`, and rejected negative `y_scale`
    in `varianceScaleEnclosure`.
  - Scoped the finiteness check in `StableBasisND::floorCertifiedSchurDiagonal`
    to relevant negative, non-skipped columns so unrelated-column NaNs do not
    fail closed while relevant-column NaNs still fail closed.
  - Required `GPR_MPMATH_PYTHON` without silent fallback in
    `BorderedCertificateEnvelope.h` and launched it via `runExecutable` using the
    `test_env` mpmath interpreter.
- Fixed macOS wheel builds on case-insensitive filesystems by separating the vendored vesin header from its version metadata in the source distribution.
- HPC benchmarks use the installed optimizer API and library thread controls, time independent complete MAP fits, and expose production ARD and model-averaging searches with covariance callbacks. Callback failures propagate as exceptions across parallel searches.
- HS-SVD posterior and covariance eigenpairs no longer depend on the OpenBLAS kernel the CPU selects: the dual-kernel eigensolve runs Eigen's self-adjoint solver on the host instead of LAPACK `dsyevr`, so GP-NEB and OCINEB take the same steps to the same bits under `OPENBLAS_CORETYPE=Haswell` and the native kernel (the OCINEB curvature test now takes 55 calls on both). The host solver is slower than `dsyevr` (about 1.6x at n=200 and 5x at n=2000); cuSOLVER builds are unchanged.
- HS-SVD predicted variance keeps an uncertified entry at `+inf` when it is
  converted to physical units. The conversion multiplied by
  `y_scale^2 * calibration`, which underflows to 0 for an output scale below
  about 1e-162, so an uncertified entry became `inf * 0 = NaN` and every finite
  entry was flushed to 0 though its physical value is representable. When that
  factor is not a finite normal binary64, each entry is now scaled as
  `((v * y_scale) * y_scale) * calibration`; otherwise the conversion is the
  previous product, bit for bit.
- Internal-coordinate retraction keeps the redundant Gabriel primitive set and solves the Wilson least-squares step from sparse primitive rows. The molecular chart now obtains its stable row space from sparse QR followed by an SVD of the compact R factor, preserving near-linear modes that a Wilson Gram matrix lost. Chart coordinates and Jacobians apply the QR factor's orthogonal transformations before the compact inverse singular values, avoiding a second squaring of the Wilson condition number. A retraction that cannot be formed or solved fails instead of silently returning the Cartesian trial; dimer translation rejects such a trial, while NEB explicitly logs and counts its documented Cartesian fallback. Exact zero dimer steps retain the cycle certificate, and a line search reports a retraction only after an accepted step or a residual within tolerance. A valence-angle target outside [0, pi] still returns that trial and an infinite residual.
- Internal-coordinate retraction no longer reports success when a line search dies on a tiny step, or when the accepted geometry has an undefined primitive gradient. The length that decides a tiny step is the spread of the involved atoms about their centroid, so translating the molecule does not change the result.
- Internal-coordinate retraction takes its anchor row space and Gauss-Newton steps from the same sparse QR and compact-R SVD as the molecular chart, so rigid-body null modes of a free molecule stay out of the row space.
- Isolated Python builds require Ninja 1.11.1 or newer. The manylinux images can provide Ninja 1.8.2, which cannot read Meson’s generated dependency rules with multiple outputs.
- Kokkos CUDA builds use RUNPATH with supported Linux linkers so the GPU runtime environment can select the installed driver ahead of toolkit stubs used during CPU-node compilation.
- Kokkos device posteriors and the Krylov gradient path now apply `hyperparameterDataTermScale()` for Student-t models, and `StudentTProcessRegression` reads the log determinant and whitened quadratic form from the resident device posterior when host `L` and `b` are cleared.
- Kokkos device selection reads the installed CMake device and vendor BLAS metadata. CUDA dependencies stay on the device translation units, while GP callers compile with the host C++ compiler.
- Lambdas in `gpr/auxiliary/Gradient.cpp`, `gpr/auxiliary/ElementPairContactFloor.h` and two tests no longer capture a structured binding. Clang 18 rejects that capture when it compiles with `-fopenmp`, which a build enables as soon as libomp is installed, so the library did not build with Clang and libomp.
- MEASURED `gpr_htst_half` applies a supplied model's geometry projection and mass rules, the same rules REFINED and SURROGATE already use.
- Meson configuration and the `RgminAbi.h` compile-time assertion now require
  rgmin C ABI 1.43 or newer, matching the optimizer symbols gpridge uses.
- Meson records the generated rgsaddle shared library as a dependency of every consumer, so clean parallel builds can link the Cap’n Proto schema after Cargo produces the library.
- Minimization now accepts curvature seeding only with BFGS, whose
  positive-curvature update defines a descent model. Saddle searches reject a
  BFGS curvature seed so it cannot overwrite their negative mode. Secant
  consistency checks now use the quadratic Hessian installed on the trained GP.
- Mixed `Sum` and `ConditionedKernel` composites propagate an exact child's posterior-mean Hessian refusal instead of falling back to a finite-difference stencil, and dispatched HS-SVD MAP Hessian-vector products build the exact `Sexpat` Hessian action only when consumed.
- Mixed derivatives of two different atoms no longer change the sign of pair type derivatives accumulated for earlier coordinates. Each coordinate pair keeps its own sign, and the pair type field remains the sum of those pairs.
- OCINEB no longer stalls behind a current-chain measurement while a fixed-image recovery owns the band: the recovery's model-growth proposal now replaces a current-chain pick on another image, as it already replaced idle and rejected-proposal picks. On the adatom band the Eigen backend re-measured one image on 139 of 149 outers and stopped at the oracle budget; it now converges in 27 calls.
- On Kokkos Serial and OpenMP builds, `cholesky`, `forward_solve_mat`, `back_solve_mat`, `cholesky_inverse` and the vector solves run the Eigen backend's kernels in place on the host matrices instead of copying them into Kokkos views, and a GP model no longer duplicates its training factor into a resident Kokkos factor. The host log determinant is the sum of the logarithms of that Eigen factor's diagonal. A failed factorization releases a device posterior together with the resident factor. Their results have the Eigen backend's bits, so the Kokkos GP-NEB oracle-call counts equal the Eigen pins. CUDA and HIP builds keep the device factorization and solves. Each of these functions starts the Kokkos runtime on first use and throws `std::logic_error` after `Kokkos::finalize`.
- On `gpr_neb_search_periodic` and `gpr_neb_search_periodic_potential`, a nonzero step of `gpr_neb_request_index_certificate` again takes precedence over `gpr_local_band_config_t::certificate_step`, as it did before the SIDPP request was added. A change that moved the request ahead of the band settings had let `certificate_step` win there. The header and the C, Fortran and Python documentation state the order.
- Pair-spline neighbor lists reuse pairs with unchanged endpoints and recompute pairs touching changed atoms. Periodic-motion checks compare their energies, gradients and Hessians with fresh lists.
- Predicted variance on the HS-SVD paths is again never negative, without a
  silent clamp. A negative computed Schur diagonal is replaced by the smallest
  nonnegative value of the outward-rounded bordered enclosure of the same
  quantity: 0 where the enclosure contains zero (counted as floored), and its
  lower endpoint where it lies entirely above 0, since binary64 cancellation
  then fell below a true value the enclosure proves positive (counted as
  raised). Where the enclosure lies entirely below 0 the entry is `+inf` and
  counted as proven negative, and where no enclosure exists (design-only
  factorization or an uncertified `M`) it is `+inf` and counted as uncertified.
  A NaN or `-inf` entry is `+inf` and counted as uncertified.
  `StableBasisND::schurFloorTotals()` reports the four counts. The latent
  variance of a training row is floored against a rounding-error bound that
  counts the whole operation depth of the term; a NaN latent value or a NaN,
  infinite or negative bound is `+inf` and uncertified. On the paths that use
  it the latent formula runs before the floor, which skips the channels it
  replaced. The local HS-SVD posterior covariance takes the same certified
  floor. Posterior covariance diagonals take the same floor, and off-diagonal
  entries keep their computed signed roundoff.
- Pytest prefers an installed gpridge when one is already on sys.path. The
  version test names the imported file when that metadata is missing, and the
  wheel test builds one wheel and checks its single METADATA record.
- Python C-API NEB searches now clear a pending SIDPP initializer request when binding-level argument validation rejects the search. The request can no longer affect the next NEB search on that thread.
- Python GP marginal-likelihood training and fixed-hyperparameter append now
  reject invalid inputs before mutating a fitted model. HS-SVD append failures
  now explain that marginal-likelihood training must materialize a Cholesky
  posterior, and R wrapper documentation describes the related update and
  calibration calls.
- Python NEB and dimer searches honor ASE `FixAtoms` constraints. The native NEB optimizes only the moving atoms and sends the full geometry to the calculator. `GPRCalculator` lets ASE apply its own constraints once to the underlying energy and forces.
- Python bindings and the C and Fortran surfaces: `logfile` takes an `os.PathLike`; `verbose=False` and `report_level=0` silence the dimer's `std::clog` progress report; `use_idpp=False` now seeds a linear band where the session builds the path, and an IDPP-family `path_method` with `use_idpp=False` raises `ValueError`; `NEBPath.image`, `neb_force`, `tangent_at` and `GPNEBResult.image_positions` raise `IndexError` for an index out of range (a bad `image_positions` index used to crash the process); a wrongly typed parameter-dict value raises `InvalidArgumentError` naming the key instead of `InternalError: std::bad_cast`; `actdist_fro` keeps its fraction when set from Python, and `default_parameters()` and `canonical_dimer_parameters()` report the 30.3 the engine uses instead of a truncated 30.3 instead of 30 (it only matters for frozen atoms between 30 and 30.3 Angstrom from a moving atom); `convergence_force_norm` is a parameter key and a `GPDimer` argument; `from_rgpot(None)` raises `NullHandleError`; `gp_neb` and `gpNEB` with `GP_AIE` or `GP_OIE` and no `gp_setup` throw instead of running without a Gaussian process; the Fortran `GPModel` wrappers take assumed-shape arrays and refuse a buffer shorter than the call needs with `GPR_ERR_INVALID_ARG`. Default numerical behaviour is unchanged.
- Python bindings now read NumPy arrays by logical element. A transposed,
  sliced, or Fortran-ordered view of positions, forces, a cell, atomic
  numbers, or a parameter array was walked as a packed buffer, which returned
  the wrong values and could read past the allocation when a stride was negative.
- RFF feature selection, the layered-RFF rebuild on a noise update and the SCG stall-latch scope now treat the ZBL, Morse and secant quadratic prior means alike. Selection no longer refuses the Morse prior, a noise update rebuilds layered features under any prior mean, and a change of the Morse or secant mean ends the stall latch.

  The GP minimizer's finite-difference consistency probe now reports its real trust distance to the oracle policy, and it moves the current point to a lower measured probe. A probe whose gradient meets `conv_tol` ends the run converged. The secant Newton seed is clipped to the trust radius and the maximum move. A secant that is not positive definite is refused with a status: the run keeps the surrogate step and reports the refusal in `secant_curvature_seed_refusals` and `last_secant_seed_status` instead of throwing.

  An OCI-NEB climbing-image burst keeps the mode seeded from the image's own secant; the dimer's band-wide replay no longer overwrites it. GP-NEB clears the secant climb direction whenever the climbing image's secant cannot resolve a mode, so the climb follows the live tangent.
- Rank-invariance integration searches use separate output directories for independent processes, preventing concurrent serial searches from sharing observation archives.
- Re-factoring the design for an SVGD prediction or Hessian sets the fitted
  targets on a resident device posterior again. The factorization conditions
  that posterior on placeholder zero targets, so a fit that fell back to the
  MAP mean read zero weights, a zero Hessian, and left the posterior
  corrupted.
- Require true-PES local-maximum evidence before treating an evaluated climbing image as a measured barrier, restoring the documented Lennard-Jones pentamer trajectory and certification.
- Restore exact internal-coordinate chart curvature after the chart's anchor
  operator moved to its compact sparse-QR representation.
- SLATE (`--linalg-mode library`), distributed GP/HS-SVD/RFF/Laplace reductions, local OpenMP/TBB/Kokkos reductions, and external engine-plugin OpenMP scopes now preserve canonical fixed-tile summation order, producing byte-identical `.con` band trajectories and posterior energies, forces, variances, and fitted hyperparameters across thread counts, MPI rank counts, and 2D BLACS process grids unless `GPR_UNCONSTRAINED_REDUCTIONS=1` is explicitly requested.
- SR1 calls `rgmin_sr1_hessian_update`, which is `sr1_hessian_update` with
  no second copy of its arithmetic. The library leaves the matrix untouched
  when any step or gradient entry is non-finite, when `δ·s` is non-finite,
  when `|δ·s|` is at most 1e-12, or when `|δ·s|` is below `1e-8 ‖δ‖ ‖s‖`.
  `δ·s` is the ndarray dot. That skip does not move the reference. A
  negative-mode seed at Hessian scale 1e-12 is one of those skips; scales
  above the floor still resolve. The local Nocedal–Wright acceptance check
  is gone. Upstream reserves 7 for
  `RGMIN_NOT_CONVERGED`, so the carried name is 8. Callers compare
  `RGMIN_HESSIAN_UPDATE_SKIPPED` by name.
- Search harmonic prefactors are now opt-in. Explicit requests retain their
  results and report failures; enabled prefactors add about 2x geometric-mean wall
  time and up to about 12x on individual systems without adding oracle calls.
  Refined uncertainty (`ln_sum_std`) is the root-sum-square, over the positive
  modes with a component outside the measured directions, of
  `sqrt(var)/(2 lambda)`, using each mode's diagonal curvature variance rather
  than the full cross-mode covariance quadratic form, which avoids quadratic
  temporary storage.
- Secant curvature now seeds saddle directions and the surrogate-index probe's
  model Hessian only from the measured-step Rayleigh--Ritz projection, defers
  unavailable consistency probes, and respects the dimer oracle budget. The
  dimer's mass-weighted Hessian walk keeps seeding from the whole secant
  Hessian, because restricting it to the measured steps moved the Ne pentamer
  MMF search onto higher-energy saddles and past its oracle budget. Band and MMF
  models no longer apply a quadratic mean across image histories; consistency
  checks and curvature seeds remain available.
- Secant pair decisions and estimates are unit independent, and the secant
  finiteness guards are tested. A disabled secant never reaches the GP minimizer,
  which a leak of any secant field into a disabled run would now fail.
- Seeding a model Hessian from a secant now takes the measured-step restriction
  as an explicit `SecantSeedSupport` option at each call site. The default and
  the dimer walk seed from the whole secant Hessian as before, and the
  surrogate-index probe asks for the measured-step projection.
- Shared Pixi native-build tasks take library and pkg-config paths from the
  selected environment, so GPU environments retain their own numerical libraries.
- Source archives carry only Cargo's registry and Git caches and omit dependency
  instruction files, cache locks and local cache databases.
- Source archives omit local configuration and hooks from legacy Cargo Git caches. The installation guide identifies the release source distribution as the source build route on macOS.
- Source distributions select their packaged Rust crate cache for every Meson
  subproject, so plain pip builds work with Cargo offline and an empty external
  cache, without requiring the platform wheel wrappers.
- Source distributions support both standalone Cargo source replacements and a Cargo Git object cache. Cargo uses Meson's configured zstd selection. Python metadata lists the bundled license files explicitly.
- Source-distribution preparation removes generated Meson redirects into
  dependency checkouts it refreshes, allowing vendoring from a configured
  tree. Project-tracked redirects and redirects to other checkouts remain
  intact.
- Squared exponential derivative blocks requested for several coordinates each hold only that coordinate.
- Squared-exponential Bayesian quadrature uses a fixed error-function evaluation order, so changes in the system math library do not shift the pinned one-dimensional posterior variances.
- Stable affine energy variance evaluates the unrepresented part of the residual kernel directly, preserving finite near-span variances with double-double arithmetic.
- The Bayesian-model-averaging grid builds each hyperparameter point's
  kernel one at a time. The grid fit ran those builds from an OpenMP loop
  while they set the model's length scale and noise, which raced under
  `-Duse_openmp=true`. The factorizations and likelihoods of the grid points
  still run in parallel, and the threaded result equals the serial one.
- The Bofill update reports the rgsaddle ABI it requires, major 1 and minor 3, and the major and minor (or stamp status) the linked library returned.
- The C API and the `.con` frame loader reject a coordinate count that does not fit in `int`, a null atom pointer, and a second destroy or a later call on a handle that was already destroyed.
- The C++ GP-NEB howto names `<gpridge/GPNEB.h>` for an installed prefix. The Muller-Brown helper in that example stays in the library sources, and the installed C API evaluates the surface with `gpr_potential_muller_brown`.
- The CHOLMOD backend factors with the simplicial up-looking Cholesky instead of the supernodal one, which ran dense supernodes through OpenBLAS `dpotrf`, `dsyrk` and `dgemm`; a dense covariance of order 64 or more now factors to the same bits under every `OPENBLAS_CORETYPE`. Dense factors are slower: 0.002 s instead of 0.001 s at n=200, 0.3 s instead of 0.055 s at n=1200 and 1.4 s instead of 0.15 s at n=2000.
- The CUDA tests and the molecular benchmark of a Kokkos build compile again. They include `KokkosBackend.h`, which needs the execution and memory kinds from the build, and only the library target passed them to the CUDA compiler.
  The CUDA build of `bench_molecular_posterior` no longer hands the host `-march` argument to the CUDA compiler.
  The shared library of a CUDA build contains the Kokkos environment assembly, which only its test calls and a plain static link left out.
- The Cartesian stencil record writes a bound that the refinement did not establish as null. It was written as inf, which is not JSON, and a reader of the record of an unresolved stencil failed.
- The EasyBuild test step compiles a registered Cargo test that is already locked without passing the flag a second time, which stopped the step before any test ran.
- The EasyBuild test step of the CUDA recipes drops the driver stub directory from the library path, so tests run against the driver of the node and no longer stop at their first CUDA call.
- The Fortran tutorial program that reads the hyperparameters now deallocates its arrays. gfortran does not free the allocatable arrays of a main program at exit, so the program leaked 360 bytes in 3 allocations, which LeakSanitizer reports.
- The GP mean potential's Hessian-vector product acquires the session's global model before it prepares the action. A parked or stale global factor is rebuilt first, as the energy and the gradient already are, so the action is the current posterior rather than the factor left in place.
- The GP mean potential's Hessian-vector product follows the prepared posterior-mean Hessian. When an exact kernel refuses at a query, that product is an error rather than a finite-difference stencil of the predicted gradient. A refusal belongs to that call: the next direction is not refused because the previous one was. The dispatched product evaluates an exact MAP preparation, and an empty or false action is a refusal rather than a stencil. A prepared HS-SVD block that does not apply is a final refusal of the dense matrix. The C API returns GPR_ERR_UNSUPPORTED and does not write the matrix, and Python raises UnsupportedError. The action columns and the fourth-order stencil are not substitutes. The C header and the C function reference describe that refusal. The prepared HS-SVD block is tried before the exact MAP kernel. Without it, the dense MAP matrix keeps a refusal by an exact term final, while a generic kernel term without an analytic contraction, alone or beside an exact `Sexpat` summand, is not a refusal and takes the columns of the prepared action.
- The Gaussian NLML directional-curvature and exact-Hessian oracles (`evaluateDirectionalCurvature`, `assembleHessianInDirections`, and `assembleExactHessianLocalDense`) now return `false` when `hyperparameterEnergyIsGaussian()` is `false`, so Student-t models do not silently receive a Gaussian Hessian under SCG, Laplace/INLA, or Hessian-based optimizers.
- The Gram, symmetry, eigen and QR residual bounds of the bordered variance
  certificate scale their Frobenius norms by a power of two when an entry lies
  outside [2^-450, 2^450], in the manner of LAPACK `dnrm2`. A double-double
  working type has the binary64 exponent range, so a nonzero residual with
  entries near 1e-200 used to square to zero and bound to exactly 0. Entries too
  small to square are covered by an explicit absolute term, and a bound that
  lands below the normal range when it is scaled back is pushed outward, so the
  bound stays above the exact norm and is positive for any nonzero residual.
  Residuals with every entry inside that range keep the previous bound bit for
  bit.
- The IRC driver uses the linked librgsaddle. `RGSADDLE_LIBRARY` and `GPR_TEST_RGSADDLE_LIBRARY` are not paths the process opens.
- The Kokkos backend uses status-returning cuSOLVER and rocSOLVER Cholesky on CUDA and HIP, retaining the GP jitter retry for non-positive covariance matrices. Vector solves use the portable matrix triangular-solve interface.
- The Lanczos IRC launch draws its seed from `sketch_seed` and drops rigid translations, and rotations of a free molecule with three or more atoms. A returned mode that is not imaginary is rejected.
- The Laplace mixture Hessian is computed only when some rank contracted a
  factor. A mixture with no contractible factor refuses instead of reporting
  a zero product.
- The Laplace mixture posterior-mean Hessian-vector product is the weighted
  sum of exact pair-kernel products at each CCD factor, scaled back to
  physical units. It no longer differences four gradient predictions. A
  factor whose exact contraction refuses fails the product instead of
  falling through to that stencil.
- The Laplace mixture posterior-mean Hessian-vector product now also
  differentiates the block-assembled mean, not only the alpha-K contraction.
  Both are the weighted sum of exact pair-kernel products. A factor that
  cannot be contracted fails the product instead of differencing four
  gradient predictions. A posterior that is not available uses the MAP
  mean's own derivative.
- The Python `_core` extension now retains the GIL on free-threaded CPython with
  all supported nanobind versions, preventing its shared mutable state from
  being advertised as GIL-independent.
- The Python extension and the GIL probe use the nanobind imported by the
  interpreter that builds _core. A missing import fails configuration instead
  of falling back to the vendored headers, and the probe fails when its
  version or headers differ from the ones linked into _core.
- The Python test extra, wheel tests and contributor environment select the
  chemfiles-enabled readcon distribution, so XYZ reader tests exercise the
  installed feature without colliding with a base readcon installation.
- The R and Julia `model_init` take `use_hssvd_backend`, and they and `model_set_hssvd_backend` pass a `gpr_hssvd_backend_t` value to the C API unchanged, so `GPR_HSSVD_BACKEND_DEFAULT` can be selected and -1, 3 or any other value outside the enum is refused with `GPR_ERR_INVALID_ARG`. The R setter used to send `NA` or a logical vector to Cholesky and truncate 2.5 to 2; it now refuses them. `TRUE`/`true` still selects HS-SVD and `FALSE`/`false` Cholesky.
- The R and Julia binding page, the C page, the Python binding page, the HS-SVD guide, the methods catalog and the numerics record now describe C ABI 1.19. They no longer say that the packages expose the 1.18 surface, that the Julia package pins minor 18, or that the C API has no HS-SVD switch. The HS-SVD guide lists the C, Fortran, R, Julia and Rust solver selectors, the methods catalog names the C setter, and the Python extension table lists `HssvdBackend`.
- The R and Julia packages load the installed librgpot SONAME from pkg-config and from the library itself. Julia package tests run on 1.10 and 1.11. The wheel-metadata policy test takes its version from meson.build. The C++ GP-NEB how-to states that gpr_neb_search accepts GPR_NEB_GP_OIE and GPR_NEB_GP_AIE when n_coords is a multiple of 3, and that only GPR_NEB_GP_LOCAL returns GPR_ERR_INVALID_ARG. The Richardson curvature bound is spelled with abs() so the generated API page is not an RST substitution.
- The SVGD and Bayesian-model-averaging posterior-mean Hessian-vector
  products are the weighted sums of exact pair-kernel products at the same
  factors the predictive mean uses. They no longer difference four gradient
  predictions. A mixture component whose contraction refuses fails the
  product; a fit that falls back to the MAP mean leaves that mean's own
  derivative in place.
- The Sexpat posterior-mean Hessian and its Hessian-vector product scale each pair by the atomistic pair length, the same length the energy and gradient kernel use. A fitted chart length no longer replaces that scale.
- The Student-t hyperparameter gradient now records its data-term scale with the posterior weights, so an update, append, retain, refit, or geometry evaluation cannot reuse an earlier training vector's quadratic form.
- The Student-t process fit now optimizes the gradient of its own objective. With the HS-SVD objective contractions on, which is the default, the energy was the Student-t one and the gradient was the Gaussian one, so the hyperparameter fit stopped at an unconverged point with a gradient norm of 27 to 60 against a tolerance of 1e-4, and the stopping point moved with the compiler's floating-point contraction. The Gaussian gradient now scales its data term by the Student-t weight `(a + n/2) / (b + S/2)` on the shared assembly, and the Student-t energy no longer reads the Gaussian HS-SVD energy shortcut. `get_tp_prefactor()` after a fit changes accordingly.
- The UMA package checker takes atomic numbers from ASE, so magnesium and bromine in the grignard cell resolve instead of raising KeyError.
- The `fake_engine` test fixture calls `dlsym` but was not linked against `libdl`, so the engine tests that load it failed to resolve the symbol on platforms where `libdl` is separate from libc (glibc older than 2.34). It now depends on `dl`.
- The bordered variance certificate bounds the rounding of its formed factor
  `B = D V sqrt(Lambda)` when entries of `B` fall below the range where the
  working type is accurate to its unit roundoff (2^-968 for double-double, the
  smallest normal for long double). The relative `gamma_3` model alone gave
  `bb ||B||_F^2`, which is 0 when the squares underflow, while each such entry
  can be off by a subnormal step. Those entries now add an absolute allowance
  `H`, and the bound becomes `bb (N + H)^2 + H (2N + 3H)` with `N` a scaled
  upper bound on `||B||_F`, which the QR term of eps_K uses as well. A factor
  with no entry near underflow keeps the previous bound bit for bit.
- The bordered variance certificate is rigorous where rounding hid error. The
  condition floor is stored rounded up. The Gram, symmetry, eigen and QR
  residual bounds add a gamma times the sum of absolute values of the terms to
  the computed norm, so a sum that cancels to zero still carries a positive
  bound. The `eps_K` margin counts the operations of the norm of the factor and
  adds the rounding of the factor's own entries. The noise report scales by the
  outward enclosure of `y_scale^2`, in the units of `gpr_model_get_sigma2`, a
  scaled bound beyond binary64 is `+inf` instead of NaN, an underflowed outward
  product no longer reports a lower bound below zero, and rounding a NaN or a
  double-double with a non-finite limb to binary64 raises an error. The design
  variance forms its cross covariance in the working type.
- The bordered-variance enclosure runs its mpmath reference with the Python Meson configured, which must provide the mpmath module.
- The chart branch of `GaussianProcessRegression::evaluateDirectionalCurvature` read only the first two entries of the direction, so a learned-noise direction contributed nothing to the curvature: on a bond-chart case with learned noise its pure-noise curvature was 0 where the true value is 0.393, and its mixed-direction curvature was 5.725 where the true value is 5.971. The curvature and `evaluateNlmlHessianVector` now build the first and second covariance derivatives for the chart from one routine, so every covariance direction and the learned log noise variance enter. The exact Hessian-vector product has tests on the chart path, with and without learned noise, against Richardson-extrapolated differences of the gradient and of the objective. A charted covariance with fixed likelihood noise now rejects a trailing noise direction, so its HVP remains exactly the covariance-parameter dimension. `test_sympy_nlml_hvp` now runs in the meson suite and as `pixi run -e symbolic derive-nlml-hvp`. The ScaLAPACK Hessian-vector wrapper in `Optimize.cpp` could not be reached, because the backend never advertises the product; it is removed, and the tie screen asks for the product through `funcmin::holderNlmlHessianVector`. `bench_scg_curvature` no longer passes a `const bool` to `benchmark::DoNotOptimize`. The installed C++ layouts changed with the exact Hessian-vector product: `gpr::GaussianProcessRegression` gained the virtual `exactNlmlHessianVectorAvailable()` and five data members, `funcmin::RgminScg` gained `hessianVectorFallback`, and `ScgCurvatureMode` gained an enumerator. The project versions only the C ABI, which does not change, and the C++ classes carry no version contract, so this breaks no documented guarantee; a C++ program built against the headers of an earlier revision has to be rebuilt. The C++ API page now says so. One measured example of the cost of `nlml_hessian_vector` is in the SCG curvature-mode note; it is not a benchmark claim.
- The checked C API fuzzers (`tests/fuzz/CapiCheckedFuzz.cpp`) now initialize their model fixtures in `LLVMFuzzerInitialize` and print `gpr_last_error()` to `stderr` before aborting if any fixture setup step fails, rather than silently returning 0 from `LLVMFuzzerTestOneInput` without fuzzing.
- The command-line quickstart uses prepared Lennard-Jones pentamer endpoints and checks convergence and the IRC certificate on the matching potential.
- The conditioning-aware allowance for a negative stable Schur complement now
  reaches the full joint ScaLAPACK covariance, resident Kokkos factors, the
  resident device posterior and the local GP. They used a fixed four-ulp
  allowance and raised `StableVarianceError` on a valid ill-conditioned case
  that the host path accepts. The joint covariance and the diagonal-only path
  share one helper, `requireStableSchurDiagonal`. A Kokkos factor reduces
  `||L||_F` on the device and estimates `||L^-1||_1` with its own forward and
  backward solves, so no host copy is read. A Schur complement that is negative
  by more than the bound, or not finite, still raises. The maintainer notes now
  state that stable mode is process-global.
  A bound of one or more is now treated as no certified digit, and an allowance
  of one or more no longer clamps a negative value to zero. The conditional
  posterior's `predictVariance` takes the plain subtraction with stable mode
  off, as `predictCovariance` does, and the active and local posteriors pass
  their factor's allowance instead of the fixed one. `ExactSum.h` no longer
  warns under `-Wpedantic`.
- The cuSOLVER backend records Cholesky and triangular-solve wall times,
  including device transfers, in the GP phase timers. Matrix-inverse
  construction contributes to the solve time.
- The default MAP hyperparameter prior weight stays annealed. The half-Cauchy on the signal amplitude and the Student-t on each length scale are scaled by the signal-variance barrier, `1e-4 + 1e-3` per data point, and that barrier keeps its own schedule. Full weight (1) remains available when a setup selects it. A full-weight default moves the pinned MAP fits: the SCG reference hyperparameters, the H2CO rotation fit, the GP-NEB oracle budgets, the default lifecycle iteration count, the harmonic GP-OIE composition trace, and the numbers printed by the C, Fortran, and RFF examples.
- The default `reproducible` linalg mode now runs the HS-SVD kernel eigensolve with Eigen's own symmetric solver on every rank and keeps the basis product whole on each rank. It used the linked LAPACK `dsyevr`, whose last bits differ between reference LAPACK and the OpenBLAS kernel sets, and from order 512 across ranks ScaLAPACK `pdsyev` and a column-split product, whose bits follow the process grid. The OCINEB bands of `test_capi_gp_neb` and `test_fortran_gp_neb` took 49, 53 or 62 oracle calls depending on `OPENBLAS_CORETYPE`, and now take the same count under every kernel set and with reference LAPACK. A failure of Eigen's solver now reaches the caller instead of falling back to LAPACK. `library` mode keeps cuSOLVER when a GPU is present, Eigen's self-adjoint solver on the host, and `pdsyev` from order 1 when unconstrained reductions are enabled. The basis product stays distributed from order 512.
- The default build (`scalar_eigen=true`) defines `EIGEN_DONT_VECTORIZE` and forces `gpr/linalg/ScalarGebpKernel.h` ahead of each library translation unit. The header specializes Eigen's scalar double product kernel so four columns of a panel stay in one vector while each entry keeps that kernel's rounding. `test_scalar_gebp_kernel` builds one source with and without the header and requires the same bits. `-Dscalar_eigen=false` opts into vectorized Eigen and forces neither the macro nor the header.
- The default build installs librgsaddle next to libgpridge, and a wheel installs it in the gpridge package directory. The drivers link that library. An installed executable finds it through the RUNPATH entry from bindir to libdir, and an installed library finds the sibling through `$ORIGIN`. The shared-library suffix follows the host.
- The default build matches develop. It compiles Eigen with `EIGEN_DONT_VECTORIZE`, pins alignment to the vectorized build, and forces `gpr/linalg/ScalarGebpKernel.h`, so dense products round from the matrix sizes alone at every `simd_baseline`. `-ffp-contract=off` stays required. `-Dscalar_eigen=false` opts into vectorized Eigen, whose packet order follows `simd_baseline` and is not the bit-stable default. `simd_baseline=auto` is `x86-64-v3` on x86-64 and the compiler default elsewhere, and a level the compiler rejects stops `meson setup`. The GP-NEB tests pin 32 oracle calls on the GP-OIE band and 55 on the OCINEB band, the counts develop measures with this scalar arithmetic.
- The deferred residual-Hessian probe resolves once for the posterior state
  that copies of a model share, so concurrent first requests no longer see a
  half-written capability. A kernel reports whether its chart supplies exact
  curvature, so a chart nested in a sum or a conditioning refuses the
  product as a top-level chart does. A refusal is no longer latched from the
  curvature at one training row: a geometry where the curvature is undefined
  refuses that query only.
- The design-variance accumulation in `StableBasisND::rangeVarianceFromDesign`
  and the kernel assembly bound now run in the working type (`WorkingReal`)
  instead of a native `long double`, so they keep their extra precision where
  `long double` is binary64. The directed margin on the bordered factor's
  `eps_K` now counts the rounded operations inside its inline `eps_pos` and
  `eps_qr` terms as well as the four additions that combine them.
- The device gradient contraction reduces the length derivatives of at most 30 pair types per pass, so an environment model with hundreds of pair types no longer exceeds the scratch memory of a CUDA reduction.
- The documentation example runner compiles C++ blocks with the `-march` flag of the library build. A block that allocates an Eigen matrix that the library frees no longer corrupts the heap.
- The documentation text index describes the Lennard-Jones pentamer
  quickstart and validates its heading against the source page title.
- The energy-variance interval gate scales training-unit endpoints by
  `y_scale^2` times the calibration factor, and the bordered noise report by
  `y_scale^2` alone, in the working type (`WorkingReal`) instead of a native
  `long double`, which is binary64 on some platforms and never rounded outward
  there. The scale is enclosed with one working step on each side and each
  endpoint is pushed outward to binary64.
  `StableBasisND::borderedNoiseReport(sigma2, y_scale, calibration)` returns the
  scaled report and decides `certified` from the scaled endpoints, `floored`
  rounded down and `certificate_gap` rounded up, so a one-ulp gap that survives
  in training units is no longer certified when it collapses under the
  multiply.
- The engine ABI stamp check reads the major, minor and layout revision from the pinned rgpot header and requires this tree's copy of that header, and every engine plugin, to match it exactly. The ASE/eOn example and the ABI table state that stamp, 1.11 with layout revision 1.
- The engine Taylor jet contract says that inputs and output must not overlap, which includes overlaps between the input ranges.
- The engine plugins built here (`libgpr_engine`, `libcpmd_engine`,
  `libcp2k_engine` and `liblammps_engine`) export `rgpot_engine_abi_stamp` with
  the stamp of the rgpot engine header they are compiled against. The engine
  loader of the pinned rgpot serves a plugin without that symbol as 1.0,
  layout revision 1, without the later optional symbols.
- The environment executor header resolves its batch type correctly when cuSOLVER's backend details namespace is present.
- The factorized and chemistry constrained hyperparameter fits profile the marginal likelihood of sf2 times (Kt + rho I). Kt is the sexpat kernel at unit signal variance and rho is the noise to signal ratio. Those fits now build that unit kernel, leaving out the current observation noise and the constant kernel, and they install the observation noise sf2 * rho. Previously the eigendecomposition used the current signal and noise, and the fitted likelihood variance was rho.
- The finite-difference Hessian-vector product no longer loses a coordinate that the direction moves by less than the floating-point spacing of its position. At `x = (1e8, 1)` along `(1e-3, 1)` the directional step moved `x_0` by 6e-9, below the spacing 1.5e-8, so the stencil dropped that coordinate and returned a 99.95 percent error. `finiteDifferenceDirectionStep` now multiplies the base step `h_0 / M` by `max(1, cbrt(||x||_2 M / 4))`, with `M = max_i(|u_i| / max(|x_i|, scale_i))`. At the default `h_0` this is `max(cbrt(eps) / M, h_r)` for `h_r = cbrt(eps ||x||_2 / (4 M^2))`, the minimum of the error model `E(h) = (h M)^2 + eps ||x||_2 / (2 h)`, truncation plus the rounding of the displacement over the whole vector: `E'(h) = 2 h M^2 - eps ||x||_2 / (2 h^2)` vanishes where `4 M^2 h^3 = eps ||x||_2`, and `E''` is `6 M^2 > 0` there. Because the rounding term belongs to the whole vector, the step is bounded and continuous in the direction: a small component of the direction on a coordinate of order one does not move it, which it did when the floor divided by `|u_i|`. The step is proportional to `relativeStep`, so the stencils at `h` and `2h` of a Richardson comparison differ. In the example the step is 1.8e-3 and the relative error 1.5e-3. Tests pin the step to this closed form, solved with sympy, check that it is continuous across `sqrt(eps)` in the direction weight, and check the Lennard-Jones cluster of the how-to with a component of `5e-8` against the analytic product to 1e-7. The step also validates `coordinateScales` once per call instead of once per coordinate, so a Hessian-vector product is O(n) in the dimension rather than O(n^2).
- The forces section of `--write-con` and `--trace-con` frames holds forces. It held the gradients, with the opposite sign, while the observation archive and readers of CON files take forces.
- The forces section of `gprd --gp-dimer-trace` frames (corpus and `trace.con`) holds forces. It held the gradients, with the opposite sign, as `gprn --write-con` frames did before.
- The hierarchical hyperparameter prior of the default `extended` model profile centres the log signal variance on the robust spread of the training energies, 1.4826 times their median absolute deviation, only when its square exceeds the likelihood noise variance, and on the variance of the energies otherwise. When more than half the energies tied, as the two symmetry-equivalent endpoints of a band do at its first fit, the median absolute deviation was their round-off: the prior held the signal variance near 1e-28 eV², the GP predicted forces near zero, and a GP-NEB between symmetry-equivalent endpoints took more oracle calls than it needed.
- The host copy of the rgpot engine header, the engine loader and the stamp check now match the pinned engine C ABI 1.11, layout revision 1. The loader accepts a plugin when the major and layout revision match and the plugin minor is at most 11, treats a missing stamp as 1.0 layout 1, and calls `rgpot_engine_available` when the plugin exports it. Caps reads stop at the size the plugin writes, so `jet_order` is zero on an older struct; `rgpot_engine_hvp` runs only when `analytic_hvp` is set; `rgpot_engine_taylor_jet` runs only up to `jet_order`; and `rgpot_engine_unload_policy` is honoured only from minor 7.
- The in-tree build SBOM records `scalar_eigen` with the other project options. The option changes numerical results, so the published build provenance keeps the value that produced the binaries, alongside `simd_baseline`.
- The install consumer calls `minimage_version`, the symbol minimage exports, instead of `mi_version`. The install smoke test builds `tests/cinstall/minimage_consumer.cpp`.
- The internal-coordinate retraction counts the gradient recheck of an accepted geometry in its Wilson-row total.
- The linkcell wrap is d-SEAMS/linkcell `36ae8eb7` (crate 0.4.3), the
  merge of PR #39 on main. `f345776`, the merge of PR #38, is an ancestor,
  and a Clang build links one OpenMP runtime instead of two. Clang builds
  need LLVM's `libomp` and `omp.h` at configure time. The Spack recipe
  stays at `f345776`.
- The local HS-SVD posterior covariance no longer runs the certified Schur floor
  when `--stable-posterior-variance` is on. The stable reduction marks an entry
  it cannot certify with NaN for its caller to refuse, and the floor had turned
  that NaN into `+inf` and counted it in the process-wide floor totals before the
  refusal.
- The local leave-one-out hyperparameter gradient is the derivative of each
  neighborhood's predictive density, holding that neighborhood fixed. It no
  longer differences the scalar objective. A directional block that does not
  assemble makes the objective non-finite instead of falling back to that
  difference.
- The mean-Hessian dispatch takes the random-feature route before any
  uncertainty-mode arm, the same order the predictive mean uses. A model
  whose exact solve was replaced by random features no longer contracts the
  Laplace, SVGD or BMA factors it dropped, which disagreed with the mean by
  a few percent. The mixture and chart arms run only when the mean does.
- The measured soft-mode walk that follows a refused saddle certificate in the dimer allows a model error of the force tolerance times the Euclidean length of a step. It used the dual norm of the configured force norm, the sum of the step lengths of every atom, which on a molecule absorbed a model that predicted the wrong sign of the energy change; the walk then accepted and widened steps whose force rose many times. On the Birkholz set the dimer of Grignard takes 656 calls instead of 848 and oxirane 301 instead of 356; every other reaction is unchanged.
- The measured walk off a soft second negative mode lets its per-atom step bound grow under the trust-region rule: a step on the bound whose energy the model predicted and whose measured gradient it reproduced within the force tolerance doubles the bound, and a refused step halves it back toward the limit. The four-point curvature check before the stencil covers every model mode inside the stencil resolution. Oxirane takes 311 oracle calls at four ranks with two threads in place of 409.
- The noise floor report (`tryBorderedNoiseReport`,
  `gpr_model_get_noise_floor_report`) rejects an output scale that cannot
  convert training units to `gpr_model_get_sigma2` units: one that is not
  finite and positive, or whose square overflows or falls below the normal
  binary64 range. It used to fall back to a scale of 1 there and return the
  training-unit noise, floor and certificate gap as physical values. The C API
  returns `GPR_ERR_INVALID_ARG` for it. A scale of exactly 1, disabled output
  normalization, is still reported in the training units, which then coincide
  with the physical ones.
- The one-shot `[hssvd]` line now reads `[hssvd] dual-kernel rank=R of nobs=N cond(Psi)=C`. It used to print `rank=R/0`, where the 0 was the Mercer mode count that the dual-kernel basis never has, so a rank-5 basis on 551 observations read as a rank-0 one.
- The pair-type, species-environment, additive-pair and geodesic-heat kernels
  report an exact mean curvature. A sum of one of them with a chart pullback is
  therefore exact and is not probed at a training row where the chart curvature
  is undefined.
- The pinned rgpot engine loader refuses a newer ABI minor, or a different
  major or layout.
- The posterior-mean Hessian-vector product of a random-feature (RFF) mean,
  used when RFF replaces the exact GP or carries the Laplace-slice mean, is now
  exact: cosine-feature curvature through the descriptor Jacobian plus the
  inverse-distance descriptor curvature. It previously differenced four
  gradient predictions.
- The prior-free marginal-likelihood gradient no longer gathers a replicated N x N inverse under ScaLAPACK or SLATE. Those backends take the trace from the distributed factor and never read it, so the gradient values are unchanged and only the per-rank memory goes down.
- The random-feature replacement fits the residual of every prior mean that is
  added back at prediction, not only the ZBL one. With the Morse prior or the
  secant quadratic mean active and ZBL off, the prior used to be counted in both
  the features and the prediction, and the validation copy used to ignore the
  Morse and secant priors.
- The rgpot engine header copied into this tree matches the pinned revision 4a5a7321: ABI 1.11, layout revision 1, including the jet order on the capability struct and the optional cache, Taylor-jet and unload symbols. That revision contains eba7181d, so rgpot:ipi_driver_ase is registered only when the Python that runs the suite can import pytest, numpy and ase.
- The rgpot fast pair-list build strips Cargo color sequences from Rust’s native linker flags, so forced-color logs do not corrupt the libc link argument.
- The rgpot wrap pins a revision whose UMA oracle compiles against torch 2.8, the torch of the `scalapack` environment. The revision pinned before called an AOTI runner member that torch 2.8 does not have, so a build with `use_rgpot_uma` failed.
- The secant consistency probe is an oracle call like any other. GPNEB measures
  it through the band evaluator, so an oracle that refuses it counts toward the
  consecutive-failure bound and leaves the probe unbought instead of ending the
  search with an error, the dimer skips it once its oracle budget is spent, and
  a probe that was not delivered is not counted as a Hessian-vector product.
- The secant quadratic GP mean now layers on an active ZBL or Morse prior.
  The quadratic is fitted to the residual of that prior, and the composite
  energy, gradient, and Hessian are exact. Combining the two is no longer
  refused.
- The source distribution uses a portable floating-point parser for rgpot plug-in configuration, including on macOS.
- The stable posterior variance check no longer applies a fixed four-ulp
  allowance to a Schur complement that follows a rounded triangular solve. A
  valid but ill-conditioned case (Gram condition number near 9e5, exact Schur
  complement one ulp of a prior near 5e9) rounds to a negative value past four
  ulps and was refused with `StableVarianceError`. The allowance is now a
  forward-error bound built from the Cholesky factor: `gamma_m m nu` for the
  substitution and `gamma_{m+1} m^2 nu^2` for the factorization, with `nu =
  ||L||_F ||L^-1||_1` and `||L^-1||_1` estimated by Hager's method, evaluated
  only when a negative value appears. It applies to the dense, StdPar, Kokkos,
  cuSOLVER and ScaLAPACK backends and to the posterior, functional, Laplace and
  conditional-posterior callers that hold the factor. A Schur complement that is
  negative by more than the bound, or whose factor has no certified digit
  (a bound of one or more), still raises.
- The stable range posterior variance of the HS-SVD basis,
  `StableBasisND::stableRangePosteriorDiagonal`, now reorthogonalizes the
  projection of the cross covariance onto the retained basis with a second
  classical Gram-Schmidt pass, as the other stable variance reductions already
  did. A single `Psi^T k` left an error of the size of the basis's loss of
  orthogonality in the eigenmode coordinates, which a nearly resolved
  unresolved tail turned into a relative variance error many orders above
  rounding. A test now compares it with an 80-digit QR projection on a basis
  with `1e-4` loss of orthogonality, where one pass misses by 7 to 20 percent.
- The stencil index certificate can bound oracle noise in its refined weak-mode curvatures. With a noisy oracle the difference of the two refinement stencils is a noise sample, not a truncation estimate, and a soft mode inside the noise could be certified negative, reporting a first-order saddle as higher order. `gprd --oracle-stencil-noise M` adds M times the measured spread to every refined error; 3.6 is three standard deviations. The default of 0 keeps the previous behaviour.
- The wheel metadata test now resolves its Python build prerequisites outside the
  checkout, fails clearly when they or Linux patchelf are unavailable, and reads
  the wheel named by `GPRIDGE_TEST_WHEEL`. CI builds that wheel once into
  `wheelhouse/` and passes it in; without the variable the test builds a single
  wheel itself. Coverage and cibuildwheel avoid redundant rebuilds.
- The workstation batch runners resolve their source checkout from the Slurm
  submission directory or `GPRIDGE_ROOT`, and write logs in the submission
  directory. They support Slurm's spooled script location and submission
  from a checkout subdirectory.
- Three C API tests held the optimizer to an exact iteration count and one to a minimum number of oracle calls. The count follows the last bits of the linear algebra library; it is now held to within three iterations of the measured one, the report and the model still agree exactly, and the oracle calls are bounded from above only. The documentation coverage check runs in an unpacked release archive, where it lists the documents of the tree.
- Three tests that bracket a value with an mpmath spectrum fail when `GPRIDGE_REQUIRE_MPMATH` is set and the test interpreter has no mpmath module. `meson test` sets that variable, so an official run does not treat a missing module as a pass. A process started without the variable skips those tests and exits 77, which Meson records as a skip. Configure points `GPR_TEST_PYTHON` and `GPR_MPMATH_PYTHON` at the python3 that has the mpmath module. `test_stable_basis_nd` is not one of them. Two tests that compared a device result with a host result bit for bit now allow a few units in the last place. On an H100 the Kokkos CUDA build failed these in the EasyBuild test step.
- True-force secant curvature now counts each measurement once and keeps its
  reference consistent. A dimer midpoint supplied by the caller, a staged or
  harvested band row and a per-image secant stream no longer add a second pair
  to the counters. A refused or energy-less pair no longer replaces the
  reference energy of the quadratic mean, and the quadratic mean now enters the
  mean Hessian on the prepared and active-posterior paths. A negative seed is
  the lowest resolved Ritz mode of the Hessian projected onto an orthonormal
  basis of measured unit-step directions. An unresolved seed keeps the current
  direction normalised, and the BFGS curvature floor scales
  with the gradient change and step it judges. Leasing a GP's quadratic prior
  keeps its use counter.
- When a kernel prepares its own exact posterior-mean Hessian, a refusal of that operator at a query is now reported as a failure. Before, the Hessian action and the dimer's midpoint Hessian silently replaced it with a finite-difference stencil of the predicted gradient. A preparation that yields no action at the query is the same refusal as an action that returns false, for `prepareMeanHessian` and `calculateMeanHessian`. In an active posterior with one exact term and one generic term, refusal of the exact term refuses the composed mean. A sum or a conditioned kernel is exact only when every child prepares its own Hessian; a child without one still uses the stencil. Kernels without an analytic Hessian contraction still use the stencil.
- When an internal-coordinate retraction fails, the NEB Cartesian fallback keeps each image's minimum-distance cap and internal-trust scaling. An empty primitive set or a failed Gauss-Newton solve no longer drops those limits and hands the raw band step to the contact floor.
- When internal-trust scaling cannot evaluate a collinear angle or a non-finite step, the NEB Cartesian fallback still applies that image's minimum-distance cap and does not rethrow.
- With `--stable-posterior-variance` on a ScaLAPACK or SLATE build, a stable
  variance that one rank refuses while it sums its Laplace factors no longer
  leaves the other ranks waiting in the collective. The refusing rank marks the
  sum invalid, every rank completes the collective, and every rank then raises
  the same `StableVarianceError`. A two-rank test covers the covariance, the
  integrated functional and the per-factor moments.
- With `--stable-posterior-variance`, the covariance form of the HS-SVD
  training-row latent identity now accumulates the diagonal exactly, as the
  diagonal form does, and refuses a value that is not finite and nonnegative
  within roundoff. It used to subtract in binary64 and floor a negative result
  to 0 through the certificate, which hid a variance that should have been
  refused.
- With the UMA oracle and no conda environment, the copy of the IRA library that drops a shared OpenBLAS keeps the run path of the library it copies, as an RPATH; it lost FlexiBLAS from it, and programs that load IRA stopped with `libflexiblas.so.3: cannot open shared object file`. The install smoke test also finds Eigen through an EasyBuild module, and the two Cap'n Proto parameter tests that run under pytest are left out where the interpreter has no pytest.
- With the dimer's analytic-curvature option on, a mode just installed from
  the posterior-mean spectrum still reports that mode's Ritz value. After
  the orientation leaves the mode, `AtomicDimer::calculateCurvature` takes
  `v^T H_mu v` from
  `GaussianProcessRegression::calculateExactDirectionalCurvature` when
  `KernelOperator::meanCurvature()` is `Exact`. A `Pullback` whose chart
  provides `CoordinateChart::directionalJacobian` is Exact, and so is a
  `ConditionedKernel` of `GeodesicHeat`. A mean that is not Exact uses the
  posterior-mean Hessian action and logs that once per search. The exact
  value contracts the direction once, through the HS-SVD product first for a
  spectral model, and does not assemble a dense Hessian. A Laplace, SVGD, or
  BMA mean is a mixture, so its exact curvature is refused and the dimer uses
  that mixture's Hessian action. The forward difference
  of the image gradients is no longer that curvature. No C symbol or struct
  changes, so the C ABI stays 1.19.
- `--rgsaddle-library` and `RGSADDLE_LIBRARY` store the selection that turns the post-convergence index test on. The linked librgsaddle runs the test, and `RgsaddleClient::load` checks its ABI stamp.
- `-Drgpot:default_library=static` with `use_openmp=false` no longer puts `libgomp.so.1` in the `DT_NEEDED` of `libgpridge`, `gprd` and `gprn`. Without an OpenMP request gpridge now passes `use_openmp=shared` to rgpot, which compiles its cell-walk OpenMP regions only when rgpot itself is a shared library; the decision used to follow the top-level `default_library`, so a shared gpridge over a static rgpot linked the archive's OpenMP references. A `default_library=both` build now also keeps the static archive serial.
- `GPNEBResult::returned_true_force` is now the oracle force, in the stopping norm, at the geometry the result returns on every exit, and infinity when that geometry has no oracle row. It was set only when a GP-OIE or GP-AIE band converged: a band stopped by its outer budget or by the wall-clock limit reported NaN, as did every Standard, AIE, OIE and GP_LOCAL band. A GP band that does not converge reports the oracle row at the image it returns from its measured anchor band.
- `GaussianProcessRegression::optimizeMarginalLikelihood` (the prior-free fit) hands back the SCG-stall latch of the MAP fit it interrupts. It used to clear the latch before saving it, so the next MAP fit retried the stalled SCG instead of starting on L-BFGS.
- `GaussianProcessRegression`, `BackendContext`, `GPNEBConfig`, `Dimer` and `AtomicDimer` have the same size and member offsets whether or not a consumer defines `GPR_LINALG_KOKKOS`, `USE_RGMIN` or `USE_READCON_DB`. A consumer compiled without the library's configuration macros used to disagree with the library about these classes, which crashed the HS-SVD documentation example. `KokkosWorkspace` moves to its own installed header, and its execution-space state is created once even when two threads make the first call together.
- `Pullback::meanHessianVector` on internal-coordinate charts now uses the
  exact directional derivative of the chart Jacobian, computed by
  forward-over-forward AutoDiff of each bond, angle, dihedral and linear-bend
  primitive, instead of a four-point difference of the Jacobian.
  `CoordinateChart` gains `directionalJacobian`; a chart that does not
  provide it makes the Hessian-vector product refuse instead of differencing.
- `bench/baselines/baker_irc_rg.py` opens the librgsaddle mapped by importing `gpridge`, including the copy in a meson build tree and the copy beside `libgpridge` in a prefix install. `RGSADDLE_LIBRARY` names an explicit file.
- `bq_train()` and `bq_train_bounded()` take `noise_var` of length `nrow(x)`, one variance per observation. Any other length is an error and leaves the model unchanged. Each exported C API wrapper now has its own manual page, and `model_set_hssvd_backend()` documents `enabled` as a `GPR_HSSVD_BACKEND_*` value.
- `gp_neb`, `run_ocineb` and `gp_minimize` no longer change the reference count of the Python oracle while the GIL is released. The search copied a function that held the oracle by value, which is undefined behaviour and aborts a nanobind build without `NDEBUG` with an `incref_check` error.
- `gpr::potentials::tersoffForces` returns the exact negative gradient of `tersoffEnergy` through forward-mode Eigen AutoDiff on each bond and angle term instead of central differences of the energy. Forces now conserve momentum to rounding, and one force call costs O(N^3) rather than 6N energy evaluations. The `step` argument is removed.
- `gpr_backend_name()` returns `"cholmod"` for a `-Dlinalg_backend=cholmod` build instead of `"eigen"`, and the CHOLMOD factor now counts toward the phase-timer factor total like the other dense backends. No C ABI symbol is added or changed.
- `gpr_minimize` and `gp_minimize` report convergence only when the oracle gradient norm at the returned point is below `conv_tol`. A small GP-predicted gradient now only proposes the stop. `x_final`, `E_final` and `G_final` are always an oracle evaluation, the best one measured when the run does not converge. `max_oracle_calls` is checked before every oracle call and is never exceeded.
- `gpr_model_init` on an already initialised C API model now rebuilds it, so a refit starts from the configured hyperparameters and matches a fresh fit. A failed re-initialisation keeps the previous model. The rgmin scaled conjugate gradient path now reports its step count when a stop request follows a finished run, instead of 0; error statuses still report none.
- `gpr_search_prefactor`, `gpr_neb_result_prefactor` and their checked variants return `GPR_ERR_INVALID_ARG` for a negative `n_coords`, and the C++ wrapper throws that status before it sizes a buffer. Posterior energy and curvature variances that are negative beyond `kNegativeVarianceTolerance` (`sqrt(eps)`) of the functional's prior scale are refused as unsupported. Before, they were set to zero, so they counted as in support and as a converged prefactor spread. Smaller negatives are round-off and still read as zero.
- `gprn --max-iterations 0` now exits with status 0 and logs `setup only (max-iterations 0): band built, not relaxed` instead of `Converged: no`, treating zero iterations as a deliberate band-setup request rather than a failed relaxation. A setup-only run spends no oracle calls beyond the band setup: the post-search IRC certificate walk (logged as `Endpoint connectivity: skipped` and `IRC time: 0s`, with no `irc_certificate.txt`), the rgsaddle index test and the `gp_local` retries are all skipped, and the barrier lines are annotated as not evaluated when the saddle image was never evaluated. A negative `--max-iterations` is now rejected with `--max-iterations must be nonnegative` and exit status 1. Nonzero `--max-iterations` runs that do not converge continue to exit with status 2 and log `Converged: no`.
- `gprn --sidpp true` and `gprn --sidpp-geodesic true` now seed the band on
  their own. Both were read only when `--idpp true` was also given, so either
  flag alone left the band at the linear interpolation; the same holds for
  `sidpp = true` and `sidpp_geodesic = true` in the `[band]` table of a run
  file. `--idpp true` with no `--sidpp` still selects the sequential variant,
  and a run with none of the three flags still starts from the linear band.
- `gprn` and `gprd` now enforce `--max-wall-seconds` inside surrogate, hyperparameter, dimer and IRC work and before oracle calls. Expiry returns the best measured state, reports the distinct `wall-clock limit` stop reason and prints `wall-clock limit reached`.
- `gprn` no longer starts the IRC certificate after a search that did not
  converge. The walk begins with a measured Hessian, 6N oracle calls, and ran
  on the highest image of an unconverged band for as long as the oracle took;
  it now prints `IRC certificate skipped: the search did not converge` and
  reports `IRC time: 0s`.
- `measureVibrationalIndex` dropped the rotations of a periodic cell when its stencil was vibrational. It asked for the free-molecule directions, so a periodic geometry was measured along 3N-6 directions instead of 3N-3. It now passes that periodicity through. The spectrum still leaves those rotations out, as the stencil along every coordinate does.
- `scripts/con_io.py` reads a gas-phase `.con` frame with a zero box as non-periodic in `read_structure`, `read_atoms`, `read_frame_atoms` and the `readcon-con` ASE hook. readcon reports such a frame periodic along all three axes. The baseline scripts and `GPLocalBand.from_con` get the same handling.
- `scripts/gp_environment_types.py` again types a gas-phase `.con` molecule as non-periodic. The readcon reader returns its zero box as periodic, which changed the neighbour lists and the types: the Baker Diels-Alder endpoints gave 12 environments instead of 8. Periodicity along a cell vector of zero length is dropped.
- `scripts/posterior_noise_baker.py` falls back to the `scalapack` pixi environment of its own checkout when `CONDA_PREFIX` is unset, not to a fixed absolute path.
- `scripts/run_doc_examples.py` now preloads the ASan and UBSan runtimes of a sanitized build tree into the Rust and compiled examples even when `GPR_SANITIZER_PRELOAD` is unset, and refuses to run an example that the loader would start without them.
- `test_stable_basis_nd` is the only Catch2 test that needs a Python with mpmath, and the default pixi environment provides that module. Configuring with Catch2 but without mpmath still succeeds and says that this test will fail. The test is not skipped.
- runOCINEB leaves the climbing-image position empty when the band has no saddle image. That missing image used to be read as index -1.


## [0.7.0](https://github.com/TheochemUI/gpridge/tree/v0.7.0) - 2026-11-17

### Added

- Python engine oracles connect ASE calculators, live LAMMPS instances and OpenMM contexts to GP band and dimer searches. A PLUMED wrapper adds static bias energies and forces, and a GROMACS quantity adapter converts results supplied by an evaluator.
- The custom EasyBuild easyblock checks installed headers, CMake/pkg-config metadata and the exported C ABI. The tagged-source generator selects it explicitly and records the choice with source and recipe checksums.
- A Spack repository under `packaging/spack` builds the develop branch and its pinned numerical dependencies.
- Native-package documentation covers C, C++, Fortran/fpm, Rust, R and Julia consumers; the small CMake example checks the loaded library's C ABI.
- `tools/campaign_csv.py` collects search counts, timings, connectivity verdicts and launch provenance from GP-OIE run logs. It also recomputes the maximum atomic force norm from the recorded climbing-image forces.
- The C API provides `gpr_model_predict_hessian_action`, which applies the posterior-mean Hessian to one direction without assembling every column.
- Spectral-element fluctuation operators, Fredholm determinant ratios, shifted determinants, stochastic log-determinants and soft-mode partition helpers are available under `gpr/quantum`.
- The UMA determinism harness supports seeded perturbed repetitions and compares saddle geometry, energy, connectivity, evaluation counts and search time.

- The covariance solver interface in `gpr/linalg/linop` serves conditioning, prediction, variances, Hessians and hyperparameter objectives. Exact Cholesky remains the default. C++ callers can explicitly select approximate objectives with `setObjectiveBackend`: `Auto` compares estimated operation counts at the fit tolerance and noise floor, while `Krylov` requests preconditioned conjugate gradients with stochastic log-determinant and trace estimates. Dense result caches require a nonempty factor identity; distributed factors use their backend cache.
- Meson accepts FlexiBLAS as the LAPACK provider when `use_openblas=false`,
  including native foss toolchains that expose their numerical libraries
  through the FlexiBLAS frontend.
- The native EasyBuild recipe generator verifies every source file against a Git tag and records archive and recipe checksums. The foss 2026.1 route includes the complete test and benchmark build on owned node-local storage.
- The UMA determinism harness replays the archived molecular inputs, preserves existing outputs and compares complete cell sets, including calls, convergence, IRC outcomes and retained band bytes.

- Python sdists and wheels take their version from `meson.build` when they are built.
  `scripts/vendor_sdist_deps.py` downloads the wraps that configure uses and vendors their Cargo crates, and the wheel build does not fetch those crates.
  cibuildwheel builds manylinux x86_64 and aarch64 wheels and macOS arm64 and x86_64 wheels. Publishing to PyPI is a separate tag or manual job and stays off until the repository is public.
- R and Julia packages call the C API in `gpr/capi/gpridge_c.h`.
  The R package is `r/gpridge` and the Julia package is `julia/GPRidge.jl`.
  Neither package reimplements the solvers.
- The band report carries `certified`, `index` and `n_certificate_calls` in the C API and the Fortran binding.
  `n_certificate_calls` counts the index certificate and is not part of the search count `oracle_calls_to_convergence`.
  `gpr_neb_request_index_certificate` asks the next search on the thread to run it.
- The local band is a C entry, `gpr_neb_search_local`, with the same opaque result handle as the other band searches.
  A failure leaves its reason in `gpr_last_error_message`.
  Fortran `gpr_neb_search_local` and Python `gpridge.neb.search_local` call that path, and `GPR_NEB_GP_LOCAL` names the mode.
- The periodic local band mode runs from Python.
  `NEBMode.GP_LOCAL` and the `gp_local_*` options, the cell, the fixed atoms and the convergence force norm are fields of `GPNEBConfig`, and `gpridge.GPLocalBand` takes two ASE endpoints with `FixAtoms` constraints and a calculator.
  On the Pt(111) heptamer pair of the periodic example with ASE's Morse calculator it converges in 20 calls against 442 for the true-force band, with barriers 1.6e-5 eV apart.
- The periodic local band runs from C and Fortran.
  `gpr_neb_search_periodic` and `gpr_neb_search_periodic_potential` take the same handle as the other band entries, `gpr_periodic_band_config_defaults` is the `GPLocalBand` record (uniform springs, a linear path, the whole band under the force tolerance), and the local knobs stay on `gpr_local_band_config_t`.
  The search does not certify; `gpr_neb_request_index_certificate` does, and the report's `certified`, `index` and `n_certificate_calls` record it.
  On the Pt(111) heptamer pair the C and Fortran bands match the Python path.
- `--potential cp2k` reaches CP2K Quickstep through `libcp2k_engine.so`, built with `-Duse_capnp=true`. The plugin hands `CP2KParams` to rgpot's `CP2KPot`, which loads the libcp2k shim `libcp2kc_rgpot.so`. The default deck is PBE with DZVP-MOLOPT-SR-GTH and GTH-PBE at 650/70 Ry, unrestricted, with OT and an outer SCF loop; `--cp2k-eps-scf` (default 1e-9) and `--cp2k-max-scf` (default 30) set its convergence, and a `cp2k` arm of `--potential-config` replaces it. `-Duse_cp2k=enabled` registers `test_cp2k_engine`, a diamond Si8 single point through the arm.
- `python/gpridge/instanton` and the drivers in `bench/instanton_gp` add a spectral instanton for thermal rate constants.
  The orbit is a cosine series.
  Newton's method solves the projected Galerkin residual at Clenshaw-Curtis nodes.
  ln κ comes from five-point Hessians through a dense Hill section.
  A Sexpat surrogate can supply the Newton curvature.
  Every trial step is still evaluated with true gradients at every node.
  `bench/instanton_gp/run10_case.py` certifies ln κ of malonaldehyde with GFN2-xTB at 100 K against the error budget of a half-ring bead instanton (`bench/instanton_gp/reference_ladder.py`).
  The wheel installs the instanton package and its bead and spectral subpackages.

- C ABI 1.11 adds `gpr_model_train_checked`, `gpr_model_update_checked`, `gpr_model_predict_checked`, `gpr_model_predict_variance_checked`, `gpr_model_predict_full_checked` and `gpr_model_predict_batch_checked`. Each takes the length of every caller buffer and returns `GPR_ERR_INVALID_ARG`, naming the buffer, for one that is too short; no existing declaration or struct layout changes. The `ForceFn` third argument, `gpr_force_fn` and the Fortran `gpr_force_interface` call it `energy_noise_rms`, which is what it always held (a standard deviation, not a variance).
- C ABI 1.12 adds `gpr_model_predict_hessian_action_checked`, `gpr_model_prediction_supported` and `gpr_model_prediction_supported_checked`. Fortran `GPModel` exposes the checked Hessian action and the model's kernel-support query; a refused buffer extent leaves its output untouched.
- C ABI 1.13 adds extent-checked marginal-likelihood training, fixed-hyperparameter append, held-out force calibration and closed-form LOO calibration.
- C ABI 1.14 adds the exact-kernel HS-SVD Schur energy-variance interval, its extent-checked variant and the corresponding Fortran model method, and `gpr_model_get_noise_floor_report`, which reports the condition-floored noise the trained factor inverts and the certificate gap.
- Production Scheme II CUDA launch sizes can be compared with Kernel Tuner while checking every result against the CPU reference. The GPU and performance guides distinguish oracle offload, matrix products, dense solves and approximate GP inference.
- Added a public development quick reference, `codemeta.json` generated from `CITATION.cff` via `cffconvert`, build-time `llms.txt` and `llms-full.txt` generation, `robots.txt`, OpenGraph and Twitter card metadata with a `1200x630` social card rendered from `assets/branding/gpridge-saddle-logo.svg`, `schema.org` `SoftwareSourceCode` JSON-LD on the documentation index, and completed package metadata across `pyproject.toml`, Meson/`pkg-config`, `fpm.toml`, `Cargo.toml`, `Project.toml`, and `r/gpridge/DESCRIPTION`.
- The native EasyBuild recipe supports the cuSOLVER backend with a CUDA runtime module and an allocation-local CUDA cache.

### Developer

- The internally threaded Rust test suite runs alone with optimization level 3, debug assertions and overflow checks enabled. Its complete case set and 900-second allowance are retained.
- A C program that links a library built with clang and `-fsanitize=undefined` needs the C++ driver, which links the C++ part of the UBSan runtime.
  The install smoke test now links its C example with the C++ driver.
- Meson fetches readcon-core and readcon-db as the source archives of their pinned commits.
  It checks each archive against a SHA-256 hash, as it does for toml++.
  The `Cargo.lock` of each archive pins every crate by its checksum, and cargo builds with `--locked`.
  The Cap'n Proto check of `c-cpp.yml` builds with `-Duse_readcon=true`.
  CI therefore compiles readcon-core and runs the tests that read `.con` files.
  Meson unpacks each archive into a directory named after its commit, such as `subprojects/readcon-core-<commit>/`.
- The Fortran Muller-Brown example and the Fortran search and handle ownership tests no longer leak under LeakSanitizer.
  gfortran does not finalize a function result that a defined assignment copies into an array, so the ownership test now assigns the `AtomsConfig` constructor result to a scalar first.
- The project version comes from the `version` line of `project()` in `meson.build`.
  `scripts/check_version_sot.py --write` copies it into `pixi.toml`, `towncrier.toml` and the Doxygen project number.
  Python packages read the version dynamically through meson-python.
  A new CI job fails when one of these copies, the `CITATION.cff` version or the `.zenodo.json` version disagrees with `meson.build`, or when another file carries a copy of the version.
- `test_kernel_properties` compares the derivative blocks of the squared-exponential, Matérn 5/2 and Sexpat kernels with finite differences.
  `-Dwith_fuzzers=true` builds a libFuzzer target with Clang for each configuration file format, `.toml` and Cap'n Proto.
  A Python test compares the dense GP posterior with scikit-learn and the HS-SVD posterior with the dense one, and a CI job runs the kernel and parser tests and both fuzzers under AddressSanitizer and UndefinedBehaviorSanitizer.

- Every code block of the tutorials and how-to pages is run by `scripts/run_doc_examples.py`: shell, Python, C, C++ and Fortran blocks under the meson suite `docs` and pytest, with the checked output stated in the block header. A block that cannot run in CI says why (`:eval no :why`, `:needs-env`, `:needs-bin`), and `docs_example_lint` fails on a block with neither. The docs workflow also runs the reference generators in check mode and a coverage check of the C API symbols against the reference page.
- An installed-package benchmark measures complete C++ GP fits, mean predictions and variances on deterministic energy-and-gradient observations, retaining numerical outputs, individual timings and optimizer status for backend comparisons.

### Changed

- Updated project citation metadata to the announced GPRidge preprint
  ([arXiv:2611.20591](https://arxiv.org/abs/2611.20591),
  primary subject `physics.chem-ph`; additional subjects
  `cond-mat.mtrl-sci` and `physics.comp-ph`) across README, docs,
  `CITATION.cff`, and package metadata URLs.

- IRC minimum checks measure the vibrational complement with true-oracle Lanczos products and reuse a spectrum at identical coordinates. A resolved negative mode stops the expansion; the absence of a negative mode requires the full complement. The Cartesian stencil handles probes that cannot be measured.
- `--irc-saddle-hessian` selects the saddle step of the IRC certificate. The default `measured` uses the Cartesian central-difference Hessian and reports its measured vibrational index. The opt-in `model` uses the fitted mean Hessian for an initial direction, verifies that direction with true forces and falls back to the measured stencil when needed. Its log and certificate identify the index as unmeasured. TOML exposes the same choice as `[band] irc_saddle_hessian`; force and connectivity criteria remain unchanged.
- The IRC certificate reuses exact stored oracle rows from the saddle stencil and evaluated band images. Nearby coordinates remain distinct. Endpoint L-BFGS relaxation has two vibrational windows; the force tolerance and connectivity rule stay the same.
- End-of-run phase reports include every iteration, nested prediction scopes count once, and the dense kernel clocks include Eigen factorization and solve work. Fit counts also identify fits that finish within their starting step tolerance.

- linkcell is pinned to `f930eca` (main after PR #14). The open-cell partner stencil depends on the cutoff and bin edge alone and its rows are clipped to each frame, so the contact limit on band steps reuses one stencil across images instead of rebuilding it for each frame.

- A `.toml` configuration file with a key that gprn does not read, such as a misspelled option, now fails to load with an error that names the key.
  Before, the loader ignored such a key and the option kept its default.
- Covering derivative GPs, including cutoff 0 and a self-owned dimer, evaluate exact-NLML directional curvature from pair tiles. The fit cache keeps coordinates only.
- Pair-spline separations and non-orthogonal CON cells use minimage. An exactly orthogonal CON box stays a diagonal matrix so the 25 Å vacuum box is unchanged.
- The Hill section of each image rung in `solve_cbe` is chosen by `quadrature.section_ladder`, which doubles it until its own change has halved within half of `kappa_tol`, instead of growing as N // 4; the image ladder takes the other half, `fluctuation_error` is the sum of the two estimates, the result carries `hill_modes`, and a fixed `fluctuation_samples` keeps N // 4.
- The index certificate of a stopped search is opt-in. `gprd`, `gprn`, the
  library band entry and the C dimer entry return the geometry whose true
  force is under tolerance and spend no further evaluation there.
  `--force-stop-certificate true`, `GPNEBConfig::force_stop_certificate` or
  a positive `gpr_dimer_report_t::certificate_step` (C ABI 1.5) asks for the
  Cartesian stencil; `--oracle-stencil` implies it.
  `gprd` prints the stencil that certified the reported midpoint on its own
  `Oracle calls (certificate)` line, apart from `Oracle calls (dimer total)`.
- `solve_cbe` and `solve_instanton` take `kappa_tol`, `fluctuation_samples` (a fixed Hill image count, the previous behaviour) and `max_fluctuation_samples`, and return `fluctuation_samples`, `fluctuation_error` and the ladder under `fluctuation`. `kappa_from_w` takes `modes`, default N // 4, which is the previous 64 at 256 images. `GFN2` takes `accuracy`, and `gfn2.scf_accuracy` derives it from the kappa tolerance; `bench/instanton_gp/malo_case.py` uses both by default.

- The documentation follows the Diataxis split: getting started, tutorials, how-to guides, reference and explanation. The `gprn` and `gprd` flag tables, the TOML key list and the Fortran module reference are generated from the sources and checked in CI, the C and C++ APIs come from Doxygen, and the Python API comes from autoapi. Install routes state their prerequisites, the quickstart uses relaxed Lennard-Jones pentamer endpoints, and the pages that described `gprn` flags, GP-NEB options, the C API and the ASE and eOn interfaces were corrected against the sources.
- Automatic random-feature selection is opt-in (`rff_features = "auto"`, `--rff-features auto`, or C `gpr_model_set_rff_features(model, -1, fraction)`). The count doubles from 1 up to the twice-overdetermined guard until the held-out random-feature posterior matches the exact GP to a fraction of the 0.0514221 eV/Å force tolerance. The default fraction is the gradient-noise standard deviation over that tolerance, so the approximation cannot move a converged decision outside the band the noise already blurs. The exact validation Gram stays under 256 MiB. A count that misses the tolerance is reported and refused. The default remains off, and the C API adds the two calls without changing an existing struct.

### Fixed

- Search drivers check `--max-wall-seconds` between surrogate, hyperparameter, dimer and IRC steps and before oracle calls. Expiry reports the `wall-clock limit` stop reason and retains measured search results. MPI participants agree the stop decision at shared phase boundaries; an expired band with unmeasured endpoints reports undefined barriers.
- Source archives carry only Cargo's registry and Git caches and omit dependency instruction files, unused dependency binding tests, cache locks and local cache databases.
- Shared Pixi native-build tasks take library and pkg-config paths from the selected environment, so GPU environments retain their own numerical libraries.
- Source distributions select their packaged Rust crate cache for every Meson subproject, so plain pip builds work with Cargo offline and an empty external cache.
- Source-distribution preparation removes generated Meson redirects into dependency checkouts it refreshes, allowing vendoring from a configured tree. Project-tracked redirects and redirects to other checkouts remain intact.
- The UMA package checker takes atomic numbers from ASE, so magnesium and bromine in the grignard cell resolve instead of raising KeyError.
- The Python test extra, wheel tests and contributor environment select the chemfiles-enabled readcon distribution, so XYZ reader tests exercise the installed feature without colliding with a base readcon installation.

- OpenMM particle masses are converted from their units, and virtual sites are recomputed when parent coordinates change. Energies and parent forces therefore use the requested geometry.
- PLUMED action parameters can use explicit host units or native PLUMED units. Failed initialization or wrapper construction finalizes the owned kernel while retaining the caller's oracle.
- ASE adapter snapshots preserve species, and calculator cache hits check periodic axes and the oracle's open state.
- Rust bindings resolve an installed C header or an explicit matching header. Missing include metadata cannot silently select a source-tree header.
- The native CMake example records its selected library directory in the executable's build runtime path.
- Package publication checks require distribution metadata to match a stable source tag. Native package manifests track the canonical project version.
- A certified GP-OIE drift whose measured force error exceeds the proposing posterior's spread restores the starting band while retaining the oracle observation. Refused drifts and measurements away from the band do not trigger that restoration.
- Campaign CPU counts use distinct logical CPUs and reject reversed ranges.
- Native packaging makes copied read-only ELF files writable before rewriting their dependencies. Installation checks apply the compiler runtime directory only to built consumers and use a clean consumer CMake build.
- Measured IRC saddle-index checks refine modes inside the coarse stencil resolution with the Richardson certificate. Resolved second negative modes retain the higher-order classification.
- The schema compatibility ledger records both IRC saddle-Hessian choices and the appended parameter field.
- Pair-spline neighbour lists size their cells by the cutoff plus skin to reduce empty-bin traversal in dilute periodic systems.

- The pinned rgmin per-atom step cap uses an equivalent comparison that compiles under LLVM 21 while retaining optimization, SIMD features and the displacement bound.
- The posterior Hessian action is recorded in C ABI 1.8; C, Fortran, pkg-config and CMake metadata agree.
- Pixi prepares the pinned cbindgen tool before building Python bindings, using an environment copy of the tool.
- Native tests create writable private copies of read-only software and keep compatibility libc paths out of host commands' library search paths while retaining those paths for linking.

- The dense covariance solver no longer memoizes variance diagonals. Each call compared and copied the whole factor and right-hand block to find a hit, and that cost more host time than the solve it saved, since the variance solve is already cached upstream. The inverse memo stays.
- The "GP kernel times" factor and solve walls include the SLATE, ScaLAPACK and reproducible distributed kernels.
  Distributed builds printed zero for both.
- `--linalg-threads` now reaches the team Cholesky, triangular solve and Gram product of the Eigen backend.
  They ran on the calling thread at every thread count, so their walls did not move between one and eight threads.
  The threads take whole blocks of Eigen's own blocking, so factors, solves and trajectories keep the bits of the one-thread run.
- With `--linalg-threads N` and the default `--kernel-threads 1`, the kernel and Hessian assembly team keeps N threads instead of falling back to one.
- `-Dlinalg_backend=slate` and `-Dlinalg_backend=scalapack` link against Open MPI without its C++ bindings.
  The bindings that `mpi.h` declares left undefined `MPI::Comm` symbols.
- Reuse an owned ScaLAPACK training factor and its inverse diagonal when only
  the observed targets change. Geometry, kernel, likelihood variance, jitter,
  nugget and ownership checks protect reuse; participating ranks agree on the
  decision collectively.
- Retain the owned distributed inverse across gradient evaluations at the same
  training factor. A changed factor invalidates it, and backend work counters
  report actual inverse builds.
- UMA AOTI exports compile with deterministic algorithms and restore the caller's deterministic and warning-only settings, including failed exports. Multithreaded scatter export tests check identical repeated outputs.

- A `.toml` configuration file that gives an integer key a float it cannot hold fails to load.
  The error names the key and says whether the value is not finite, has a fraction or is out of range.
  Before, a float such as `nimages = 7.8e19` reached an undefined conversion to `int64_t` in toml++.
  The loader throws `gpr::io::ConfigValueRangeError`, which derives from `std::invalid_argument`.
  A float for an integer field of `[oracle.parameters]` gets the same check before Cap'n Proto converts it.
  A whole float within the range of the key, such as `nimages = 7.0`, loads.
- A `.toml` configuration file with an array element that starts with a terminator, such as the `}` in `a=[}`, or with an incomplete date-time, such as `1987-03-16 1#`, gets a parse error.
  toml++ 3.4.0 did not expect either, so a build with assertions aborted on it and a build without them had undefined behavior.
- A bare key with non-ASCII letters in a `.toml` configuration file, such as `bÞҤd_`, gets a parse error instead of reaching an unreachable branch in the toml++ Unicode classifier.
  toml++ now comes from a wrap that pins the source archive of a commit on the toml++ master branch that fixes the classifier, in place of the vendored toml++ 3.4.0 header.
- A build with `b_sanitize` now writes the same `-fsanitize=` list into the `Libs` field of `gpridge.pc`.
  A program that links the sanitized library through pkg-config then links the sanitizer runtime as well.
- A build without `NDEBUG` no longer passes a null pointer to `memset` when the vesin copy in rgpot resets an empty neighbour list.
  UndefinedBehaviorSanitizer reported that call as a null pointer passed to an argument declared never to be null.
- An rgpot potential is no longer cast to its derived type before the constructor of that type runs.
  UndefinedBehaviorSanitizer reported the cast as a downcast of an object that was still a `PotentialBase`.
- Code that works on an empty Eigen matrix no longer offsets the null data pointer of that matrix or forms a reference from it.
  Such a matrix can come from a reflected path whose gauge has no constraints, a harmonic path correction without constraint columns or an affine Gaussian jet of rank 0.
  It can also come from the curvature basis of a single atom or from a Cholesky solve with an empty right-hand side.
  UndefinedBehaviorSanitizer reported each case.
- Compensated `--predict-sum` sums each TwoProductFMA expansion in `ExactSum` and rounds once.
  Classic Sexpat alpha-K energy and force, cutoff Sexpat energy, and eigen `KK'*a` follow that product.
  `CompensatedSum::addProduct` still sums the same split with Neumaier, and that sum leaves the Ozaki window and the alternating-pi cells.
- Count covariance assembly once when training delegates to cached geometry.
  Direct geometry calls and fallback assembly retain their timing scopes.
- Exact products whose binary64 rounding overflows stay in the long accumulator, so a cancelling pair plus the representable remainder `2^-1074` rounds to that value.
- Far-field kernels use the same expansion features in streamed and distributed covariance assembly and HS-SVD prediction; changing the radius or expansion reference rebuilds cached training geometry and factors.
- Fortran local and periodic band searches reject atomic-number arrays that do not match the coordinates before calling the potential.
- Fresh steering-mode measurements update their common Hessian block and couplings
  without altering the unmeasured block. Each refresh retains its oracle-call count
  and uses mass-weighted actions at the actual probe displacement.
- HS-SVD now conditions the posterior variance and covariance on the jitter as well as on the likelihood variance, at the MAP hyperparameters and in each component of the Laplace and EB mixtures.
  Its posterior mean and the dense solver already did.
  Before, the variance described a posterior with less noise than the mean.
  With a jitter of 1e-6, the HS-SVD variance at a query fell short of the dense one by up to 0.77% at a likelihood variance of 1e-4 and by up to 47.5% at 1e-6.
- Keep non-finite distances out of trust-boundary projection, stop overflowing cumulative travel, and retain the disabled drift-budget behavior for non-positive radii.
- Measured index-zero refinement uses curvature resolution in its mass-weighted physical coordinates, including heterogeneous atomic masses.
- Meson installs `GPNEB.h` and the headers its install closure includes.
  `#include <gpridge/GPNEB.h>` resolves against an installed prefix.
- Share weak-pair curvature probes across MPI ranks so each geometry is measured once. Probe batches respect the dimer's remaining oracle budget, retain absolute observations, and report an owner's failure collectively.
- The configuration key reference now says that `band.mode` cannot be `gp_local`, a mode that only the command line accepts.
- The local band mode (`--nebmode gp_local`) converges on slabs whose free layers slide over fixed ones.
  A band over fixed atoms keeps its net translation, so every substrate coordinate enters the tangent.
  The springs of the mode now space the images by the local coordinates and act on them alone (`NEBPath::setSpringCoordinates`), and each round factors the substrate Hessian together with the stiffness the tangent adds across the path, the parallel gradient over the chord length (`NEBPath::tangentStiffness`).
  With the bare Hessian a full-band step moved the rigid slide of the free slab several times too far: on the Pt(111) heptamer of OptBench two of 13 starts no longer converged and one island start reached another saddle.
- The potential factory compiles with clang.
  With clang, a `capnp::word` can be neither copied nor moved, so a `std::vector` of words cannot be resized, and the factory now keeps a Cap'n Proto potential configuration in a `kj::Array<capnp::word>`.
- The spectral instanton no longer scores the Hill fluctuation determinant on a fixed 256 images (512 at 150 K), whose error on GFN2 is first order in 1/N; the image count now doubles under Richardson extrapolation until the relative tolerance `kappa_tol` on kappa (default 1e-6) is met, and the error estimate is reported.
- With the HS-SVD solver and the default `Predictive` variance convention, the variance at a training configuration now includes the likelihood variance.
  The dense solver includes it there, as HS-SVD does at every other point.
  Before, HS-SVD reported the latent variance alone there.
- `gpr_dimer_config_defaults` and an unflagged `gprd` now read one parameter block, `applyGprdDimerDefaults`.
  The C search starts from that block, so the method names, the noise channels and the iteration limits cannot drift from the CLI.
- `pkg-config --define-prefix` now finds the headers and the library of an install whose libdir is `lib/<triplet>`, such as the Debian and Ubuntu default `lib/x86_64-linux-gnu`.
  `gpridge.pc` gives `includedir` and `libdir` relative to its own directory.
- A Morse, xtb, tblite, uma or lj setting loaded from TOML is the PotentialConfig arm of that name, and rgpot receives that arm.
- gprn again loads a platinum `potential.toml` whose `[oracle.parameters.morse]` table sets `de`, `a`, `re` and `cutoff`, and evaluates that Morse potential.

- Python bindings and the C and Fortran surfaces: `logfile` takes an `os.PathLike`; `verbose=False` and `report_level=0` silence the dimer's `std::clog` progress report; `use_idpp=False` now seeds a linear band where the session builds the path, and an IDPP-family `path_method` with `use_idpp=False` raises `ValueError`; `NEBPath.image`, `neb_force`, `tangent_at` and `GPNEBResult.image_positions` raise `IndexError` for an index out of range (a bad `image_positions` index used to crash the process); a wrongly typed parameter-dict value raises `InvalidArgumentError` naming the key instead of `InternalError: std::bad_cast`; `actdist_fro` keeps its fraction when set from Python, and `default_parameters()` and `canonical_dimer_parameters()` report the 30.3 the engine uses instead of truncating it to 30 (it only matters for frozen atoms between 30 and 30.3 Angstrom from a moving atom); `convergence_force_norm` is a parameter key and a `GPDimer` argument; `from_rgpot(None)` raises `NullHandleError`; `gp_neb` and `gpNEB` with `GP_AIE` or `GP_OIE` and no `gp_setup` throw instead of running without a Gaussian process; the Fortran `GPModel` wrappers take assumed-shape arrays and refuse a buffer shorter than the call needs with `GPR_ERR_INVALID_ARG`.
- A dimer force stop counts as converged only after a Cartesian index stencil at the stopped midpoint measures exactly one negative mode. This uses the existing certificate and its default stencil step. A stop that is not certified, such as the zero-force plateau of a Cu2 EMT dimer beyond the cutoff, ends unconverged with the new stop reason `uncertified_force_stop` (`GPR_DIMER_STOP_UNCERTIFIED_FORCE_STOP`). The stencil's calls are reported as `n_certificate_calls`, and `GPDimer.oracle_calls` includes them. `gpr_dimer_report_t.certificate_step = 0` now selects the library step. OCI-NEB keeps its band certificate. gprd without `--force-stop-certificate` now runs the dimer's own stencil and prints `Converged: no` for an uncertified force stop; with the flag or `--oracle-stencil`, gprd's certificate decides and `Converged:` reports that certificate. The dimer's `max_oracle_calls` is checked before every oracle call and is never exceeded. A search stopped by the budget reports the best midpoint it measured.
- The environment executor header resolves its batch type correctly when cuSOLVER's backend details namespace is present.
- The cuSOLVER backend records Cholesky and triangular-solve wall times, including device transfers, in the GP phase timers. Matrix-inverse construction contributes to the solve time.
- Documentation shell examples use the Python interpreter selected by `--python`, including its virtual environment. Example subprocesses release their pipe handles when a page finishes.
- Failed documentation examples print bounded tails of redirected logs before their temporary directories are removed.
- HPC benchmarks use the installed optimizer API and library thread controls, time independent complete MAP fits, and expose production ARD and model-averaging searches with covariance callbacks. Callback failures propagate as exceptions across parallel searches.
- `gpr_minimize` and `gp_minimize` report convergence only when the oracle gradient norm at the returned point is below `conv_tol`. A small GP-predicted gradient now only proposes the stop. `x_final`, `E_final` and `G_final` are always an oracle evaluation, the best one measured when the run does not converge. `max_oracle_calls` is checked before every oracle call and is never exceeded.
- The documentation text index describes the Lennard-Jones pentamer quickstart and validates its heading against the source page title.
- The command-line quickstart uses prepared Lennard-Jones pentamer endpoints and checks convergence and the IRC certificate on the matching potential.
- Rank-invariance integration searches use separate output directories for independent processes, preventing concurrent serial searches from sharing observation archives.
- The workstation batch runners resolve their source checkout from the Slurm submission directory or `GPRIDGE_ROOT`, and write logs in the submission directory. They support Slurm's spooled script location and submission from a checkout subdirectory.
- The Morse test reference uses the closed-form Morse expression; third-party project notices are recorded in `THIRD_PARTY_NOTICES`.

### Deprecated

- `AtomicDimer.get_final_force_at_mid_point()` returned the gradient, not a force. Use `get_final_gradient_at_mid_point()`; the old name returns the same values and emits a `DeprecationWarning`. In C++, `AtomicDimer::getFinalForceAtMidPoint()` is `[[deprecated]]` in favour of `getFinalGradientAtMidPoint()`.

### Removed

- `PotentialWrapper::from_rpc_client` and the `PotClient` forward declaration: the factory was declared and never defined, so a call failed at link time. The `_core` module no longer declares `Py_MOD_GIL_NOT_USED`, so a free-threaded interpreter turns the GIL back on when it imports it; the module had no synchronisation to back the declaration.
- Unsupported root CMake and Nix build entry points are removed. Meson builds remain supported, including the installed CMake package for downstream consumers.

## [0.6.0](https://github.com/TheochemUI/gpridge/tree/v0.6.0) - 2026-11-01

### Added

- C ABI 1.2 adds `GPR_DIMER_STOP_MEASURED_INDEX_ZERO` (11), mirrored in the Fortran module; the Python termination reason names it `measured_index_zero`.
- C ABI 1.2: `gpr_neb_search_gp` and `gpr_neb_search_gp_potential` run the
  GP-OIE and GP-AIE NEB modes from C with an atoms handle and GP settings,
  `gpr_ocineb_search` adds the climbing-image dimer bursts
  (`gpr_ocineb_config_t`), and `gpr_neb_result_report` fills a versioned
  `gpr_neb_report_t` from any NEB result. The Fortran module binds them,
  `gpr_atoms_create` (frozen atoms, types, atomic numbers), the full and
  batch GP predictions, `gpr_neb_search_potential`, the status and
  introspection calls. The suite checks the Fortran `bind(C)` layouts against
  the C structs and builds the examples against the installed
  `gpridge.pc`.
- The Python package exports `__version__` and a `GPRidgeError` exception
  hierarchy; exceptions raised in `_core` are translated into it, and
  `NotTrainedError` remains a `ValueError`. `GPNEB` and `GPDimer` accept
  `logfile` and `trajectory` and offer `attach`, as ASE optimizers do, with one
  step per oracle call.
- The `gpr/quantum` module adds GP-accelerated imaginary-time path tools:
  ring-polymer instantons with harmonic bead and bath corrections, compact
  fixed-time arcs and turning contours for band proposals, affine Gaussian
  models for conservative native proposals, and information-based selection of
  band force measurements.

### Changed

- `gprd --dimer-index-recovery` applies the complete Cartesian acceptance stencil directly to the initial converged midpoint. Recovery candidates receive measured chemical and surrogate direction checks before repeating that stencil. The Hessian of the fitted posterior mean proposes the second mode; the weak-pair probe measures the Ritz pair of the dimer's mode and that proposal, which proves a second negative mode when its larger value lies below minus the measurement's asymmetry (Courant--Fischer). A proven soft second mode seeds the measured partitioned-RFO refinement from the surrogate Hessian corrected along the measured directions, and the complete stencil judges the refinement's end point; a probe that proves nothing, or a hard second mode, falls through to the stencil. Each measured geometry is assigned to one MPI worker and included in the oracle-call ledger.
- Scheme II forms FP64 and builtin INT8 products with runtime CPU dispatch and vectorizes signed-residue preparation. Its integer bounds, rounding direction, scalar fallback and selected BLAS backend are preserved.
- The documentation follows tutorials, how-to guides, reference and explanation
  sections, with a `gprn` tutorial, generated C, Fortran and Python references,
  and a nitpicky Sphinx build in which every warning fails.
- The rank-local SVGD objective shares atomic-distance derivative geometry between
  covariance assembly and likelihood gradients. Particle posteriors are fitted
  independently for each prediction.
- `gpr_neb_search` and `gpr_neb_search_potential` refuse `GPR_NEB_GP_OIE` and
  `GPR_NEB_GP_AIE` with `GPR_ERR_INVALID_ARG`; they ran those modes without a
  GP surrogate.

### Fixed

- GP training covariance blocks are conditioned on the floored observation noise
  throughout, mixed energy and force blocks share one statistical inverse,
  spectral inverse conditioning includes the nullspace, distinct nearby
  observation geometries are preserved, and residual posterior fits keep their
  iteration limits.
- GP-OIE, GP-AIE and OIE bands keep the uniform spring law once every image is measured, so the measured convergence check uses the force the surrogate relaxation converged. A fully measured band could otherwise read the energy-weighted spring difference as residual force and spend one oracle call per outer iteration until its limit. Standard and AIE bands keep energy-weighted springs.
- Measured saddle recovery preserves input masses for moving atoms and uses the physical step space for molecular, periodic and anchored systems. Its energy-model allowance follows the selected force norm, and every oracle probe observes the caller's evaluation budget.
- Measured saddle refinement preserves transverse negative-curvature directions at vanishing gradients and contracts inaccurate energy trials before applying the saddle-region floor.
- Saddle polishing now restricts Newton steps and force acceptance to the system's allowed Cartesian coordinates. Periodic systems retain rotations, fixed atoms remain immobile, and rigid modes are removed only where the configured system has those symmetries.
- The GP dimer no longer re-measures the terminal Hessian after small surrogate
  moves. When the measured terminal rotation completes its expansion without a
  negative curvature, the dimer keeps that Hessian; a later stencil refusal
  within one dimer separation of the same midpoint stops the relaxation as
  `MeasuredIndexZero`, and `gprd` leaves the point by the partitioned
  rational-function refinement it already uses for higher-order midpoints.
  Before, each 1e-3 A move restarted a complete expansion at two oracle calls
  per direction until the phase budget ran out.
- The NEB and dimer contact floors calibrate to the geometry they protect: the
  band to its endpoint contacts and the dimer to its starting midpoint, not to
  archived observations of earlier searches, which can hold the collapsed
  contact the floor exists to block. The band re-selects only its own archived
  observations, compares pair keys by value, and keeps the chord of a band whose
  fixed atoms lie outside it.
- The gprd and gprn drivers build and install without the test suite. A release build with `-Dwith_tests=false` installs both; the new `with_drivers` feature option (auto: on for a top-level build, off as a subproject) leaves them out of library-only builds such as the Python wheel.
- The joint posterior covariance under the HS-SVD stable basis stays positive semidefinite at near-duplicate points: discarded directions take a complement weight bounded by the basis resolution instead of the inverse noise alone, which overweighted them when the noise sat at its conditioning floor.
- The measured partitioned-RFO refinement that leaves a higher-order midpoint with a soft second mode is a trust-region walk. Each step is the restricted partitioned rational-function step on the Cartesian radius, the constrained solution that keeps the maximized-mode component a clipped free step loses, defined at vanishing mode gradients; the radius starts at and never exceeds the dimer's maximum step, since a longer Cartesian step along a torsion stretches the bonds of the turning fragment at second order, which the quadratic model carried along the walk does not predict. A step is accepted when the measured energy change departs from the modelled one by no more than the energy a converged force makes over the step, in the configured force norm, scored under the scale-free trust-region thresholds that halve the radius on rejection and restore it after a clamped step; the defect of the modelled gradient at the trial is recorded with each step. After a rejected step, and before an index-one model ends the walk, the model's two lowest modes, and every further mode whose curvature lies inside the resolution of the stencil or expansion that produced the Hessian, are measured by one Hessian action each at the dimer separation, so the curvatures that steer and end the walk are measured rather than carried by secant updates over a long descent, and a weak mode the model ranks higher cannot end the walk with an inferred sign. The walk takes the dimer's outer-iteration limit and oracle budget; it ends when a trial coincides with its origin at coordinate roundoff, handing its end point to the next dimer search, and is abandoned for the order-one restart only when it steps below `--dimer-energy-floor`, the higher endpoint energy below which no first-order saddle between the endpoints lies. The driver's soft-mode verdict compares the force response of the measured Hessian over one maximum step along the second mode with the convergence force. Before, steps were accepted whenever the force stayed below three times the previous step's, and a walk from a Grignard midpoint took hundreds of full-radius steps along a model the measurements contradicted, wandered 20 A and ran the four-rank search into its time limit; and a weak mode outside the two measured ones ended a walk with an inferred index-one model that the complete stencil then refused, at the cost of a second stencil and walk.
- Wheels and installs carry the libraries `_core` needs: `librgpot` installs with
  `libgpridge`, `_core` has an `$ORIGIN` build RPATH for the packaged library,
  and `_core.pyi` matches the built module.


## [0.5.2](https://github.com/TheochemUI/gpridge/tree/v0.5.2) - 2026-10-29

### Changed

- Scheme II uses runtime-selected vector kernels for exact FP64 residue products, bounded signed-integer accumulation and residue preparation. Scalar fallback and the selected BLAS backend remain available.
- The rank-local SVGD objective reuses full derivative geometry for covariance assembly and likelihood gradients within each evaluation. Particle posteriors are fitted independently for each prediction.

### Fixed

- A shared isotropic length scale sums force-kernel derivatives over every pair type. Live and cached-geometry paths expose the same two hyperparameters and preserve reordered parameter selection.
- Covariance derivative documentation states the signs used by the energy and force blocks.


## [0.5.1](https://github.com/TheochemUI/gpridge/tree/v0.5.1) - 2026-10-28

### Added

- GP-backed line-integral and imaginary-time paths can qualify surrogate steps against native forces.

### Changed

- Corrected the clone directory in the installation and contributor guides.
- SOAP descriptors reuse a system's neighbour list for repeated requests at the same cutoff. On the Pt heptamer atomic GP-NEB start the first outer iteration drops from 285 s to 56 s on one thread, with identical oracle calls and band forces.

### Fixed

- Sparse energy and derivative observations use their stored channel positions in covariance assembly, prediction and Laplace estimates, including distributed backends.
- Training geometry preserves coordinates supplied independently for each observation channel and validates their widths.
- Cached bordered factors reject reuse when observation-channel identities change.
- Selective path refits retain native-owned endpoint observations and enforce the observation budget.
- A fixed nearest-frozen count whose anchors do not span a plane (fewer than three, or all on one line) now rises to the nearest anchors that do, when the frozen atoms offer them. Two anchors left the rotation of the moving atoms about their axis invisible to the pair-distance features, so the CuH2 dimer with two Cu neighbours stopped at 501 phases on three of four starts.
- Both vendored `Potentials.capnp` copies in the rgpot wrap patch match the pinned potentials-schema revision, so Cap'n Proto builds pass the rgpot schema-sync tests again.
- LI-String endpoints follow the spring pull towards their neighbour, projected onto the turning contour, as in LI-NEB. Scaling the endpoint force by the mean interior force let the endpoint residual vanish with the interior, so on the inverted harmonic surface the endpoints stopped 0.025 off the axis and the action fell 2.6e-3 short of LI-NEB.
- The `NebParams.forceNorm` ordinals are recorded in the schema, and the `ForceNorm` and `LineIntegralString` headers are installed with the library.
- The frozen-atom set keeps its feature ordering when a reselection leaves it unchanged, invalidates fitted models after a clone is removed, and the band session persists the removal of inactive frozen clones.


## [0.5.0](https://github.com/TheochemUI/gpridge/tree/v0.5.0) - 2026-10-25

Release 0.4.0 (tag `v0.4.0`, 2026-10-21, the source of the JCIM reproducibility package) has no section of its own. Its changes are listed here with those of 0.5.0.

### Added

- A band run writes its whole training set to `band.h5` under `/training` (`positions`, `gradients`, `energies`), so the fitted GP can be rebuilt from the band file alone. It also writes the final training set as `<archive>/training` and the fitted kernel as `<archive>/kernel.txt`; a `gprd` run seeded from that archive starts from the band's kernel and the pruned training set instead of every archived oracle call.
- Both command-line programs share their Argum potential options and native
  rgpot constructor registry. `--list-potentials` reports compiled support.
  Oracle parameters use the canonical Cap'n Proto `PotentialConfig`, carried
  inside the unified run configuration or supplied with `--potential-config`.
  Owned native backends retain batch evaluation, uncertainty channels and their
  advertised concurrency restrictions.
- C ABI 1.1, additions only: `GPR_ABI_CHECK()`, `gpr_abi_version`,
  `gpr_last_status`, `gpr_last_error_copy` and `gpr_status_name`; the status
  codes `GPR_ERR_SIZE_LIMIT`, `GPR_ERR_ORACLE`, `GPR_ERR_UNSUPPORTED` and
  `GPR_ERR_ABI`; `gpr_set_linalg_mode`, `gpr_set_linalg_threads`,
  `gpr_set_training_product` and `gpr_check_model_package` for the
  `--linalg-mode`, `--linalg-threads` and `--training-product-library` options
  and the model package ISA check; `gpr_dimer_search_report` with the
  convergence flag, stop reason and zero level of a dimer search;
  `gpr_neb_result_convergence_status`; `gpr_potential_from_force`. A
  `gpridge.pc` pkg-config file is installed, and `abi/gpridge_c.symbols`
  records the exported functions.
- Distances take the minimum image along the periodic axes of a slab or a
  wire only. A cell row of zeros is an open axis: `geometry::PairBox` builds a
  minimage `mi_pbc_cell` for such a cell, takes the nearest image over the
  lattice of the other rows and none along the open ones, and every distance,
  descriptor and pair-cutoff consumer reads the mask from the cell it already
  receives. A cell with three nonzero rows keeps the `mi_cell` path bit for
  bit. `subprojects/minimage.wrap` and the CMake fallback pin minimage main at
  bc7780d. `InputParameters::cell_periodic` (default all periodic) zeroes the
  rows of the open axes when the GP takes its cell.
- GP-NEB accepts an explicit convergence force norm through the command line,
  TOML and binary configuration. The selected norm applies to physical forces,
  band forces and the force error used for posterior refits. The default keeps
  the atomic saddle and Euclidean whole-band criteria.
- GP-OIE image GPs in `gprn` assemble the joint energy-force prior through `ManifoldEnergyForceKernel` on an `InternalCoordinateChart` when molecular internals exist, including the classic CHEMGP and GPRD_ZBL profiles on the global model (per-image charts remain EXTENDED-only). Off-manifold directions keep zero prior variance. `--gp-geodesic-image-prior` composes the geodesic heat kernel with the chart kernel; each component keeps its own parameters and pair metric, and a NEB seed transferred to GPRD preserves them.
- Hyperparameters of the charted (composite) Sexpat kernel are fitted. `optimize()` maximizes the marginal likelihood with its exact gradient under an attached `InternalCoordinateChart`, and `evaluateDirectionalCurvature` supplies exact second derivatives, including the configured log prior, so SCG's curvature mode works without a secant fallback. When the configured objective is a leave-one-out one, `optimize()` fits a charted kernel on the marginal likelihood for that call and restores the objective afterwards.
- Meson option `use_rgmin` and CMake option `GPRIDGE_USE_RGMIN` build GP hyperparameter fitting and dimer steps on rgmin; builds without it keep the built-in solvers. Meson and CMake refuse an rgmin whose header declares a major other than 1 or a minor below 28 and name the required and found versions, and the first rgmin call at run time compares the compiled-in ABI stamp with the library and raises an error naming both. The installation guide states the required ABI.
- Native fit replay reports phase times, work counts, and sampled peak memory for
  each MPI rank. The snapshot excludes archive loading and training-error checks.
- Optional mimalloc allocation (3.5.3 or newer) and scoped heap containers are available. Containers retain heap ownership across handle destruction and allocator rebinding, and preserve element destruction and alignment. The default allocator remains the system allocator; mimalloc 3.5.3 tolerates the early `free(NULL)` calls glibc 2.44 makes during C++ locale initialization.
- Path-union internal coordinates keep Gabriel edges from the path endpoints, the climbing image and the current band, so a forming or breaking bond stays in the internal-coordinate chart. `gprn --relative-neighborhood-graph` selects the parameter-free Toussaint relative-neighbourhood graph, a Gabriel subgraph, instead.
- Python: `set_linalg_mode`, `linalg_mode`, `set_linalg_threads`,
  `set_training_product`, `training_product_configured`,
  `check_model_package`, `backend_name`, `abi_report`, `check_abi` and
  `_core.__version__`; `GPNEBConfig.linalg_mode` with the `LinalgMode` enum;
  `GPNEBResult.convergence_status`; `AtomicDimer.restart_along_weak_mode`,
  `refine_saddle_from_measured_hessian`, `restart_from_higher_order_point` and
  `get_energy_zero_level`. `get_termination_reason` names
  `invalid_atoms_configuration`, which it reported as `unspecified`.
- Sexpat pair vectors, `InternalCoordinateSet` bonds and the cutoff-free Gabriel and relative-neighbourhood bond graphs fold displacements through the minimum image whenever the 3x3 cell is nonzero, so periodic systems bond across the boundary instead of through the box. A zero cell keeps the Cartesian isolated-molecule path. `gprn` forwards its declared lattice into the topology.
- Terminal dimer rotations keep measured Hessian directions in a Krylov subspace at each fixed midpoint, and each proposed Ritz mode is checked against an actual endpoint force before its curvature can certify convergence. Independent curvature directions are batched across oracle ranks; a measured negative mode rejects early, and positive saddle certification needs the complete physical space. Rotation probes stay in the observation archive without growing the GP training matrix, and requested index checks run before terminal rotation.
- The C API adds `gpr_potential_from_force_with_uncertainty`, so C callers can wrap a force-with-uncertainty function as a potential. Python adds `PotentialWrapper.from_rgpot` and `gpridge.from_rgpot`, which accept either a real `rgpot::PotentialBase` object or a plain callable.
- The C++ library provides typed kernel operators `Sum`, `Pullback(chart)`, `Project(N) = N K_q N^T` and `Kronecker(k, M)`.
- The Fortran module binds the NEB, dimer and minimizer searches
  (`gpr_neb_search`, `gpr_dimer_search`, `gpr_minimize`) with `bind(C)`
  callback interfaces, `DimerConfig` and `DimerReport` types, and
  `stat`/`errmsg` arguments in the style of the intrinsic statements, together
  with the runtime configuration calls and `gpr_check_abi`.
- The NEB driver accepts the dimer's `--nn-frozen`, `--radius-only` and
  `--evict-frozen` controls. Frozen-atom selection is applied before loading
  the initial GP environment and retained during the search. These controls
  change the surrogate representation; the physical potential retains every atom.
- The `gprd --weak-mode-continuations COUNT` option permits bounded continuations along a weak mode when the complete Cartesian stencil leaves the saddle index unresolved. The default allows three continuations. The displacement uses the measured curvature rate and its effective mass, with the dimer translation limit as its upper bound. Every resulting midpoint must pass the force and index checks. A midpoint that remains uncertified retains that verdict and returns exit code 2. Search call counts include the rejected stencils and continuation measurements.
- The `gprn` outer-iteration report line carries `hmode=` (hyperparameter fit in force), `hit=` (INLA mode-search iterations), `nsvd=` (stable-basis eigenfactorizations so far), per-iteration wall times (`pt_asm`, `pt_fac`, `pt_obj`) with the objective count `nobj`, and the resident size (`rss_mb`, `rss_peak_mb`, `rss_peak_phase`). The heap is trimmed at each outer boundary on glibc. Dimer phase logs time pair fitting, chart fitting and support expansion separately.
- The converged climbing image carries a first-order-saddle certificate (`certifyClimbingImageIndex`, `--ci-index-certificate`, default true). It tridiagonalises the non-rigid Hessian by Lanczos on measured Hessian-vector products (2(3N-6) oracle calls, reported in their own `certificate=` bucket) and accepts the image only when the lowest curvature is negative and the second is non-negative. A refused image runs a standalone GP-dimer escape from the displaced image (`runIndexEscapeGpDimer`), with the band restart from the moved image as fallback, and the outcome prints as "Climbing-image index certificate: ...". `--index-test dimer|lanczos` selects the index test; a dimer that spends its 16-rotation budget is reported as unresolved.
- The first GP dimer tutorial gains a surface example: a gold adatom on a frozen
  Al(100) slab under EMT, converging to the bridge site of the hop between
  hollows in about ten oracle calls.
- The unified configuration schema carries `schemaVersion` (version 2), and
  readers refuse a newer message. `LinearAlgebra` gains `mode`, `threads` and
  `trainingProductLibrary`, set from a `[linalg]` TOML table (`mode`,
  `threads`, `training_product`) and applied by `gprn --config` as
  `--linalg-mode`, `--linalg-threads` and `--training-product-library`. The
  suite checks every field ordinal against `schema/*.capnp.ordinals`.
- `--band-certificate-force-scale 0` selects a constant-free band certificate (`gpr::neb::detail::bandDiscretizationCertificateHolds`) that compares the true perpendicular force at the climbing image with the chord leak `|F_along| tan(phi/2)`; a positive scale keeps the force-scale tier, and `--band-leak-bound true` requires the leak to be within the force tolerance. A whole-band midpoint check (`certifyBandMidpoints`, reported as "Band midpoint certificate" and folded into `Certified:`) requires the climbing image to be at least as high as the surrogate energy at every segment midpoint. A refused midpoint is measured with at most one oracle row per segment before the refusal stands. `--gp-manifold-chart <bool>` gates the classic-profile manifold chart.
- `--gp-initial-log-move DISTANCE` (gprd and gprn, default 1) bounds how far the first step of a cold rgmin MAP fit moves the hyperparameters, in log units; 0 leaves the first step to the solver. `--gp-initial-log-move-scope first-step` caps only the first step of a cold fit, while the default `session` bounds the opening step of every line search in the session. C++ callers use `RgminOpt::setInitialLogMove`.
- `--gp-variance-convention latent|predictive` selects the posterior variance every backend reports. `latent` (the driver default) removes the likelihood nugget from the prior so the Cholesky and stable-basis backends agree; `predictive` is the classic `get_variance.m` definition.
- `--hyperparameter-mode rgmin_scg` runs the NLML hyperparameter fit through rgmin SCG (Liu-Storey conjugacy) in builds that link rgmin. The built-in SCG stays the default mode.
- `--linalg-threads N` on `gprn` and `gprd` sets the dense linear-algebra thread count (Eigen, OpenBLAS when linked) and records it in the provenance dump; the OpenMP runtime is left to the oracle adapters, whose compiled kernels are reproducible only single-threaded.
- `--neb-band-engine rg-saddle-ode12r` and `rg-saddle-ode12r-exp`
  run rgsaddle's ODE12r band stepper (Makri, Ortner and Kermode, J. Chem.
  Phys. 150, 094109, 2019): forward Euler on the projected band force with
  an embedded second-order error estimate, residual-controlled acceptance
  and an adaptive step, one band evaluation per trial whether or not the
  trial is kept. The `-exp` variant applies the per-image exponential
  metric of Packwood et al. (J. Chem. Phys. 144, 164109, 2016) inside the
  band projection, as Eq. (9) and (10) of the Makri paper write it, through
  `rgsaddle_band_set_exp_precon` (rgsaddle ABI minor 22), with the energy
  scale estimated on the first step. That band relaxes to the minimum
  energy path of the metric's geometry, on which the Euclidean
  perpendicular force does not vanish, so the inner relaxation converges
  on the metric residual the library reports (Eq. (11) of the paper)
  instead of the surrogate perpendicular force. Both run on the linked
  librgsaddle. `--rgsaddle-library`, or `RGSADDLE_LIBRARY` when the flag
  is omitted, stores the index-test selection and is not a path the
  process opens.
- `--nebmode gp_local` relaxes a band on a pair-additive spline baseline fitted to every measured force plus a local GP residual on the atoms that carry the path, and measures one image per outer iteration. Each round opens with the local atoms and their shell moving against a standing substrate on the pairs that touch them, then hands over to the full band. On the OptBench Pt heptamer and Pt island it converges in 20 and 15 oracle calls against 442 and 347 for the true-force CI-NEB control, in 0.084 s and 0.075 s against 0.100 s and 0.079 s on one core with the vectorised Morse oracle.
- `--restricted-variance-acquisition` (default off) sends an interior image to the oracle when its proposed-position energy variance exceeds the fitted likelihood noise s^2.
- `--training-product-library scheme2:fp64` and `scheme2:int8` select CPU implementations of Ozaki Scheme II: residue products on FP64 GEMM or on INT8 GEMM (MKL, oneDNN or a portable kernel), recombined exactly with the Chinese Remainder Theorem. The reproducible distributed factorization, its extension, the wide triangular solves, the inverse and the Gram products then take their products from the engine and their panel work from fixed-order kernels, so the factor is identical at every rank and thread count with threaded integer or FP64 GEMM.
- `--training-product-library scheme2:int8:provider=cuda` runs the INT8 Scheme II engine on NVIDIA INT8 tensor cores (`-Dscheme2_cuda=true` builds `libgpr_scheme2_cuda.so`). Residues are formed, multiplied and reconstructed on the device with the operations of the CPU engines, so products, factors and solves keep the bits of `scheme2:fp64` at every rank and device count.
- `ActiveLearningSession::setEvidenceRefitTrigger` conditions acquired rows that the posterior explains at the held theta until the contradiction evidence accumulated since the last hyperparameter fit reaches one nat. `measuredRowsAgreeWithPosterior` reports the evidence. Off by default.
- `GPDimer` honours `ase.constraints.FixAtoms`: the fixed atoms are the frozen
  atoms of the dimer's atoms configuration, the dimer's coordinates,
  observations and orientation cover the moving atoms only, and the fixed atoms
  come back with exactly the coordinates they went in with. Any other constraint
  type, or a constraint that fixes every atom, raises `ValueError`.
- `GaussianProcessRegression::fittedHyperparameterInformation` returns the observed information of the fitting density in free log coordinates, with the matrix mapping them to the packed kernel and noise parameters. The density includes the MAP penalty, the kernel priors, the fit rows and the target scale. `setRetainFittedHyperparameterDensity(true)` retains the snapshot; it is off by default and the call returns false when the model no longer holds the fitted parameters.
- `GaussianProcessRegression::setOutputScaleFloor` floors the output standardization scale at sqrt(jitter) * rms(|G|) * rms(|R - mean R|), so a near-flat energy target no longer amplifies the standardized gradient targets without bound. A wide energy range is unchanged. Off by default.
- `GaussianProcessRegression::setSkipUnchangedSubsetFit` skips a hyperparameter fit when an append leaves the farthest-point subset, theta, noise and fit configuration unchanged; the new rows are conditioned at the held theta. `setSubsetFailureEscalation(false)` keeps the subset estimator when the subset fit does not converge, and retries on all rows only if the objective is not finite. Both are off by default.
- `NEBPath::setSpringRestLengths` gives NEB springs per-segment rest lengths, and arc-length reparametrisation places images at the cumulative rest-length fractions. A band refinement resamples the converged band at the chord-leak equidistribution (`detail::chordLeakSpringRestLengths`), grows the image count by at most a factor of three, and holds that spacing while the refined band relaxes; `--neb-hold-refined-spacing` (default true) controls the hold.
- `StationaryKernel` combines a squared distance with a radial function of it, and scale, sum and product close the radial leaves. `SquaredExponential` and `Matern52` report the first and second derivatives of the stationary value (right-hand derivatives on a nonnegative squared distance for Matern 5/2). On a coordinate chart, a stationary radial supplies the joint energy and gradient blocks from the value and these two derivatives.
- `gpr::ConstrainedChartCovariance` builds the Jidling constrained covariance `K = N K_q N^T` on the `InternalCoordinateChart` tangent basis, so off-manifold directions have zero prior variance.
- `gpr::bo::minimize` searches a boxed parameter vector with a scalar ARD squared-exponential Gaussian process: it takes a loss callback, trains in the unit cube, and picks the next point by expected improvement or a lower confidence bound. Logarithmic bounds put positive scale parameters on a log axis. The scalar Gaussian process takes the kernel as an argument and builds a scaled Euclidean distance with a squared exponential when none is passed. `gpr::potentials::tersoffEnergy` provides the Si-O Tersoff energy with central-difference forces.
- `gprd --gp-dimer-trace off|auto|<dir>` writes the dimer loop trace to a readcon-db Corpus (one trajectory per phase, energy and frame_index in CON metadata). The training ObservationArchive is unchanged. HDF5 remains a fallback when no corpus is attached.
- `gprd --gp-learn-noise [true|false]` learns the joint [E,F] likelihood noise with SCG under the NLML objective, as `gprn --gp-learn-noise` does. The trailing log(sigma2) entry joins the hyperparameter vector and the objective scaling treats it like the log-magnitude.
- `gprd --gp-seed-archive DIR` seeds the dimer training set from the rows of a readcon-db observation archive (raw energies, as `gprn` writes them), so a dimer started from a band-placed guess begins with the observations the band already paid for.
- `gprd` and `gprn` take `--linalg-mode reproducible|library`. `reproducible`, the default, keeps the tile-ordered distributed factorization, solves and inverse with single-threaded products inside each tile, so a run gives the same bits at every rank and thread count. `library` calls the ScaLAPACK (or SLATE) routines with the BLAS threaded at `--linalg-threads`, as before the tile kernels; its rounding depends on the process grid. Changing the mode drops every cached factor, inverse and replica.
- `gprd` prints the final midpoint energy, force norm, curvature and coordinates in a parseable block at the end of a single-ended run. A second identical nonterminal convergence witness is treated as a fixed point of the outer loop, and the run stops with a stated reason instead of repeating up to the outer cap.
- `gprn --gp-ls-seed-chemical-floor` (default off) floors each pair type's length-scale seed, and the MAP prior's per-pair anchor, at the covalent descriptor scale 1/r_bond. This keeps a spectator pair that barely moves along the path from seeding a collapsed length scale.
- `gprn --gp-reactive-types` (default true) gives atoms whose covalent bond set differs between reactant and product their own atom type `Z<n>*`, so the Sexpat kernel fits separate length scales for reactive pairs and keeps those of spectator pairs. `gpr::geometry::assignReactiveAtomTypes` compares the two bond graphs (Cordero radii, minimum image, 1.25 (R_a + R_b) tolerance), and `loadAtomsConfigurationFromFrame` takes the product frame.
- `gprn --metatomic-lebedev N` averages the oracle over a Lebedev-Laikov SO(3) node set (N = 6, 14 or 26; default 0, off), and `--oracle-ira-align` (default false) aligns the structure with rigid IRA immediately before each oracle energy evaluation. Both stay off by default, leaving the `--metatomic-rotations` path unchanged.
- `gprn --neb-band-engine <kind>` selects the inner-band stepper: `rg-lbfgs` (the default when rgmin is linked), `rg-fire` (rgmin FIRE2), `rg-saddle` (rgsaddle band session on the linked librgsaddle), `rg-saddle-rtr` (Riemannian trust region, trust radius from `--neb-lbfgs-max-move`) or `internal-lbfgs` (the built-in stepper, the default without rgmin). Unknown kinds exit 1 and list the valid values. `rg-saddle` also works in builds without rgmin; `rg-lbfgs` and `rg-fire` need it. Python exposes the choice as `BandEngineKind`.
- `gprn --potential cpmd` builds `libcpmd_engine.so` when `-Duse_capnp=true`. The plugin hands CPMDParams to CPMDPot, and CPMDPot loads `libcpmdc.so`. The deck is a 14 angstrom cube.
- `gprn --rgsaddle-library TEXT` selects the index test on the linked librgsaddle and, when that selection is set, tests the converged saddle for index 1 with a lowest-mode session on the true surface; `--index-test lanczos|dimer` picks the mode finder (default `lanczos`). `--rgsaddle-refine true` refines the band maximum with a partitioned rational function optimisation, and `--sella-min true` settles the result with SellaMin. `--rg-minmode-dimer true` (OCINEB option, default false) runs the climbing-image burst with the Dimer minimum-mode finder instead of the built-in `AtomicDimer`; Python binds it as `OCINEBConfig.rg_minmode_dimer` and `GPNEBConfig.rgsaddle_library`, and the Cap'n Proto config carries it as `rgMinmodeDimer`.
- `gprn --saddle-polish-force F` (library `gpr::neb::polishSaddleOnSurrogate`) Newton-polishes the converged climbing image on the surrogate with true-force verification, one oracle call per accepted step, on the complement of the rigid-body space, until its max true-force component is at most F. The energy uncertainty left at force F is F^2/(2 lambda); the run reports the remaining quadratic correction. Polish calls count as outer (to-convergence) calls.
- `gprn --verbose` prints the oracle target planner stages (`[acq-plan]`), the inner-phase exit state (`[inner-exit]`), the support-boundary staging (`[drift]`), the fixed-point selection (`[fixed-point]`) and a withheld hand-off bypass (`[handoff]`).
- `gprn` accepts `--potential cpmd`. The oracle is `libcpmd_engine.so` through the rgpot engine table, with BLYP at 70 Ry. Silicon is sent as `LMAX=D` and `LOC=D`, nitrogen as `LMAX=P` and `LOC=P`.
- `gprn` and `gprd` accept `--oracle-path engine|direct` (default `direct`), `--potential-library` and `--engine-dir`. With `engine` the potential runs through its rgpot engine plugin instead of the backend compiled into the binary; `uma` and `omol` map to `libuma_engine.so`. Rank 0 prints the library, engine ABI version, params arm and model digest, and the tracking run records them.
- `gprn` and `gprd` accept `--potential lammps` with `--lammps-params`. The oracle is `liblammps_engine.so`, which dlopens `liblammpc.so`. A parameters file names the pair style, the coefficients and the atomic-number map.
- `gprn` and `gprd` can select Scheme II matrix products during Cholesky and HS-SVD training
  with `--training-product-library`. The GEMMul8 adapter keeps binary64 inputs
  and outputs, reuses device buffers, and limits its modular workspace.
- `gprn` parses TOML configuration through one unified schema, preserves its defaults, and rejects invalid enum names and value types.
- `pot::EnginePotential` wraps a potential reached through an rgpot engine plugin (the versioned `rgpot_engine_*` C function table), checks the ABI version, and adapts to `PotentialWrapper` with the engine variance as force noise. `pot::resolveEngine` and `pot::openEngine` map a `--potential` name to its engine library and params message (explicit path, then an engine directory or `$RGPOT_ENGINE_PATH`, then the loader search path). `pot::reportEngine`, `pot::formatEngineReport` and `pot::recordEngineProvenance` report the library path, ABI version, params arm and model SHA-256.
- gpridge compares the C ABI stamp of the loaded readcon-core library, and of the loaded readcon-db library, with the stamp in the header it was built against. The check runs before the first frame is read or written and before an observation archive or trace corpus opens, and a mismatch fails with both stamps named. A `static_assert` repeats the major and minor test at compile time.
- gpridge compares the rgpot-core C ABI stamp of the loaded rgpot library with the header it was built against before the first rgpot potential is built, and fails with both stamps named on a mismatch. Meson and CMake reject an `rgpot.h` that does not declare major 1 and a stamp, and a `static_assert` repeats the test at compile time. The installation guide lists what the stamp covers and what it does not. `gprd` and `gprn` print a `[startup] abi` line per checked library, in the format of the `[startup] engine` line (library, header stamp, loaded stamp, status verified or UNVERIFIED), `gprn --dump-cli-args` repeats them, and a configuration without the rgpot-core header warns at configure time and reports rgpot-core as UNVERIFIED.
- gprn and gprd accept --potential eam_al and --potential tersoff when the Fortran kernels are in the build.

### Developer

- GP fit and kernel internals avoid redundant work: the HS-SVD basis serves the exact-curvature probes, SCG uses the cached Cholesky factor and a training-side alpha-K contraction, appended observations reuse the Cholesky factor, covariance tiles reuse destination storage, LOO calibration is certified from the Cholesky diagonal, ScaLAPACK gradient traces are matrix-free, and the band's expected-improvement pick uses an energy-only variance probe.
- Prediction, chart fitting and conditioning internals changed without interface changes: the Cholesky backend predicts through inverse-distance descriptors, environment residuals contract in feature space, chart fits stream geometry rows, and conditioned searches reuse regularized factors when pruning.
- The Birkholz board runner takes an `ORACLE=metatomic|uma` switch; charged cells run under UMA with the cell's charge and multiplicity passed as `--uma-charge` / `--uma-spin`.
- The engine plugin path has a direct-versus-engine parity test (`test_engine_parity`, 1e-10 eV and eV/A) over stored Baker and Birkholz geometries; the C++ API HTML from doxyYoda is published at `/api-cpp/`; unbuilt top-level twin copies of `gpr/` sources are deleted and configure fails if one reappears; `GprMeanPotential` evaluates on the engine `force`/`forceBatch` surface with batched GP predict/variance.
- The rgsaddle client takes request structures and signatures from the runtime's published C header; builds pin that header without compiling or linking the runtime.
- The suite builds the C API from strict C99, runs Muller-Brown NEB and dimer
  searches through the C, Fortran and Python bindings with failing oracles,
  checks the exported C functions against their record, checks the Cap'n Proto
  ordinals, reads the HDF5 band datasets back bit for bit, and fails when the
  Python stubs and the extension disagree. One page per binding sits under
  `docs/orgmode/bindings`.
- Unreachable NEB training-prune, best-path force-ratio gate, second-growth state and dimer Eq. 19 estimate code, and duplicate root-level ParameterDefaults sources, are removed.

### Changed

- For training sets with energy and all Cartesian derivatives, distributed
  Cholesky likelihood fits assemble inverse-distance kernel blocks on the ranks
  that own them. The fit stores those blocks without replicating the full
  covariance matrix. The blocks include the kernel nugget, likelihood noise and
  numerical jitter; the constant covariance enters through a rank-one update. (#distributed-fit-covariance)
- GP-NEB reports mixed band forces as ``max_band_F`` and measured image forces as
  ``max_measured_neb_F``, with the number of measured interior images. The band
  diagnostic plot reads both log names and labels the mixed quantity explicitly. (#force-provenance)
- Measured saddle recovery restores a contracted step radius when the measured
  gradient change agrees with the Hessian model, within the configured step
  limit and with independent saddle validation. (#measured-recovery-radius)
- Distributed Cholesky rank-one updates communicate once per matrix block while
  retaining the sequential rotation arithmetic. Both distributed linear algebra
  backends use this update path. (#rank-update-communication)
- The reproducible linear algebra mode uses the fixed tile order for SLATE
  factorizations, substitutions, inverses and posterior covariance products.
  It applies to ordinary binary64 products as well as Scheme II products. (#slate-reproducible)
- C API errors carry their cause: an allocation failure returns
  `GPR_ERR_ALLOC`, an LP64 index limit `GPR_ERR_SIZE_LIMIT`, an invalid
  argument `GPR_ERR_INVALID_ARG` and an oracle that fails past the bound of the
  search `GPR_ERR_ORACLE`, where 0.3.0 returned `GPR_ERR_INTERNAL` for all four.
  Every failing call leaves a message; several returned a bare code. A callback
  that writes a non-finite energy or force is a rejected trial in the dimer and
  NEB searches and ends `gpr_minimize`, which trained on the value before.
- CUDA prediction products reuse pinned host and device storage per caller
  thread. Each batch transfers its operands and offsets together, then returns
  the results through a private stream. Changing the CUDA device releases the
  storage on its owning device. The exact product accumulation is unchanged.
- Classic-profile hyperparameter refits are capped at the training-revision cadence and skipped when the objective is stationary at the current theta. The stationarity test takes its curvature from a gradient probe of the current objective when no cached model exists, so the one-step refit and the skip engage instead of running the full optimizer every outer iteration.
- Climbing-image-only GP-OIE spends one oracle row per outer iteration where the search moves, not three or four: a trust-radius stop evaluates the frontier image, the force-convergence stencil buys the two neighbours of the climbing image, and h-refinement at the ridge is driven by the midpoint certificate (the chord-leak report forces a pass only under `--band-leak-bound` or the measured band tier).
- Distributed triangular substitution collects immutable factor panels in groups, preserving the arithmetic order while reducing row collectives.
- Full canonical tile updates can write directly into distributed matrix storage while keeping the same arithmetic order.
- GP hyperparameter fits accept a step by approximate Wolfe conditions (Hager and Zhang 2005, equations 4.1 to 4.3) when objective rounding hides a decrease near stationarity, with a relative value window of `1e-6`. The additional path requires both slope conditions; gradient stopping keeps the configured criterion.
- GP-OIE climbing-image activation requires the eOn force threshold (`max(ci_activation_tol, ci_activation_factor * F0)`) and an interior energy maximum on the current band, instead of also requiring posterior peak confidence and band-wide variance convergence. The stricter checks run on the accept path (force tolerance, mountain-pass, band maximum, path ceiling, adjacent-perpendicular MEP certificate), so a band that keeps moving no longer starves activation.
- In builds that link rgmin, the INLA posterior-mode search uses rgmin Newton/RFO steps confined to the hyperparameter log-box, and the meson setups pass `-Duse_rgmin=enabled`.
- Pin the CON reader to its 0.17.1 release and the observation store to readcon-db 0.2.0. Both use the same published reader.
- The CON reader handles empty input and trailing whitespace consistently across
  serial and parallel parsing.
- The NEB spring constant ceiling defaults to 5.0 eV/A^2 (the eOn value) in `gprn --spring-constant`, `GPNEBConfig`, the C API `gpr_neb_config_defaults` and the Python `GPNEB` / `GPNEBSession` constructors, up from 0.1. At 0.1 a steep exothermic band tears within one relaxation and hides the barrier inside one segment, so the climbing image never activates.
- The band row ceiling scores each training row with a factor taken in observation-major order, so every precision block is a solve on the trailing rows of that factor. The collective call shares the covariance blocks and the per-row scores out across the ranks. On the ethane hydrogen abstraction band in library mode the scoring takes about a third of its former time (4.7 s to 1.7 s on rank 0), with the same oracle calls and barriers.
- The dimer uses a requested Cartesian stencil to decide terminal index recovery,
  avoiding a separate projected Hessian measurement and terminal mode rotation.
  Searches without that stencil retain the adaptive index check.
  A higher-order rejection enables a measured negative-pair check between complete
  stencils. That check requests an escape when both curvatures are negative; the
  full Cartesian certificate decides whether the saddle is accepted.
- The internal-coordinate retraction stops at least-squares stationarity (step, damped step, residual decrease, or `J^T r` below machine resolution) instead of iterating to an epsilon target that redundant primitives cannot meet. `retractLinearizedReport` exposes the iteration count and residual.
- The native readers use readcon-core with CON 3.1 support, corrected restart
  parsing, and indexed trajectories. Observation archives use readcon-db with
  compressed CON storage and automatic growth of the database map.
- The rgmin and rgsaddle backed engines are named `rg-` throughout where
  they were `dest-`. The `--neb-band-engine` values are `rg-lbfgs`,
  `rg-fire`, `rg-saddle`, `rg-saddle-rtr`, `rg-saddle-ode12r` and
  `rg-saddle-ode12r-exp`; the option and configuration key
  `dest-minmode-dimer` / `dest_minmode_dimer` is `rg-minmode-dimer` /
  `rg_minmode_dimer`, with the Cap'n Proto field `rgMinmodeDimer` at the
  same ordinal; the Python `BandEngineKind` members are `RgLbfgs`,
  `RgFire`, `Rgsaddle`, `RgsaddleRtr`, `RgsaddleOde12r` and
  `RgsaddleOde12rExp`; the C++ classes are `RgLbfgsEngine`,
  `RgFireEngine`, `RgsaddleBandEngine`, `RgsaddleClient`, `RgMinMode`,
  `RgSellaMin`, `RgSellaSaddle` and `RgEonNebEngine`, and the test
  targets `test_rg_lbfgs_engine`, `test_rg_fire_engine`,
  `test_rgsaddle_client`, `test_rg_eon_neb_engine` and
  `test_rg_dimer_rotation`. The old names are not accepted.
- The rgpot pin moves to the revision that publishes the rgpot-core ABI stamp. Since the previous pin it also brings the UMA contract fixes (an edge count outside the exported graph's range is refused, a charge, spin, task or composition the package lacks is refused, molecular input coordinates keep their precision, package publication retries through sharing violations), reuse of cached variance and stress, per-handle computed and served counts on the evaluation cache, validation of eindir callback results, collective MPI hosts, and process-lifetime NWChem engine handles. UMA-driven searches can change.
- The stencil-index helpers expose a two-mode rejection test using eight gradient evaluations. A negative bound detects at least two negative modes within the measured error envelope. The production driver uses the complete Cartesian stencil for each continuation and final acceptance.
- `gpr_neb_config_defaults()` in the C API and the Python session / `GPNEB` prepare path default `lbfgs_max_move` to 0.1 A (0.2 in 0.3.0), matching `GPNEBConfig`.
- `gpridge.gp.GaussianProcess` accepts partly periodic cells, such as a slab
  with `pbc=(True, True, False)`, where it raised `NotImplementedError`. It
  passes `atoms.pbc` to the core as `cell_periodic`, and the core takes the
  minimum image along the periodic axes only, in training and in prediction.
  Only the cell vectors of the periodic axes must stay fixed between
  observations.
- `gprd` measures its interatomic trust against every observation rather than the seed rows alone, so the trust region grows with the dimer's own measurements. Dimer translation applies the Sella MaxInternalStep trust and a Gauss-Newton internal-coordinate retraction before a true-PES evaluation, so a GP trial cannot hand a collapsed geometry to the oracle.
- `gprn --spring-constant` defaults to 5.0 (0.1 in 0.3.0) and `--gp-adaptive-prune` defaults to true (false in 0.3.0); `--help` and `docs/cli_reference.md` list these values. Pass `--spring-constant 0.1` or `--gp-adaptive-prune false` to restore the 0.3.0 behaviour.
- `gprn` and `gprd` reach UMA (`--potential uma|omol`) through the rgpot engine
  plugin by default. `--oracle-path direct` selects the compiled-in backend and
  stays available for one release; potentials without a generic engine keep it.
  The engine library is found without a flag next to a packaged runtime's install
  prefix, in a development build tree, or through `$RGPOT_ENGINE_PATH`,
  `--engine-dir` and `--potential-library`; when it is missing the run stops with
  an error naming every place searched. Both drivers print and record the oracle
  path each run used.
- `gprn` and `gprd` refuse `--hyperparameter-mode` values other than `scg` together with the classic profiles (`chemgp`, `gprd_zbl`), which fix the NLML/SCG fit. In 0.3.0 the option was accepted and silently overridden.
- `gprn` endpoint pre-assignment keeps the input atom ordering when the minimum-distance re-pairing would add covalent bond changes between reactant and product; the log line reports both bond-change counts.
- gprn and gprd spend about one second less per run. Ranks launched on one
  node leave Open MPI's libfabric BTL unopened (its close sleeps for a second
  in MPI_Finalize), every band rank loads its potential at the start of the
  search, and only the reporting rank hashes the model, on a worker thread
  beside the engine load.

### Fixed

- RgminLbfgs, RgminScg, INLA and non-inertial RgminOpt sessions request no global
  step cap by default through negative `maxmove` in the pinned rgmin 0.5.2.
  Inertial RgminOpt sessions keep their $\log(2)$ cap. RgminOpt, the dimer
  stepper and the L-BFGS band engine clear rgmin's default per-atom displacement
  cap; each retains its own optimizer-specific bound.
- The restore-or-continue policy learns from measured climbing-image forces.
  Surrogate forces and the band relaxation phase do not update its reward or
  its reference force. A pending decision waits for its measured outcome before
  the policy samples another arm. (#continuation-measured-force)
- GP-NEB continuation sampling retains uncertainty after repeated zero rewards.
  The sampler uses a uniform Beta prior with fractional measured rewards and
  waits for a measured climbing force before updating the selected arm. (#continuation-reward-prior)
- Measured climbing-image steps, band recovery and saddle polishing evaluate
  each requested position on one MPI rank and share the result across the
  search communicator. Oracle session restarts propagate to every rank before
  value collectives. (#measured-step-mpi)
- Prediction arithmetic selection leaves training accumulators unchanged. Ozaki products retain cancellation residuals across slices, exponent windows, and chunks, with one final binary64 rounding. The CUDA product checks transfers and releases buffers on failure. GPU libraries must export `scheme_ii_product_launch_v2`. (#predict-product)
- A GP-OIE acquisition the oracle refuses is a rejected trial: the next outer
  chooses another acquisition, and more than eight refusals in a row stop the run
  with the consecutive-failure error, in place of an early unconverged stop. A
  climbing-image dimer that stops on oracle failures fails that refinement and
  returns the band, without claiming convergence, in place of ending the run.
- A UMA model package exported on an AVX-512 host no longer dies with an illegal
  instruction at its first force call on a host without AVX-512 (AMD EPYC). The
  drivers and the engine registry read the `AOTI_CPU_ISA` field of the package
  metadata, compare it with CPUID, and refuse a package the host cannot execute
  with a message naming the package, its ISA and the missing extensions.
- A `gprd` oracle row coalesced into its nearest EMD representative counts as a degenerate probe, so the degenerate-probe handback arms instead of the dimer bouncing on one representative for hundreds of outer iterations.
- A build with `use_rgpot_uma` or `use_rgpot_metatomic` and the RPC arm compiles
  rgpot's `potserv` again: the server includes `MetatomicPot.hpp`, and the rgpot
  wrap now patches its targets to carry the torch, metatensor and metatomic
  headers the engine targets already use. A full `ninja` succeeds in the
  scalapack environments, and `rgpot_potserv_builds` fails when it does not.
- A converged midpoint whose complete stencil shows a soft second negative mode, a weak mode the refinement resolves negative or a coarse curvature within twice the stencil resolution, is now left by partitioned rational-function steps measured on the oracle. The steps start from the stencil Hessian, update it by Bofill from each measured gradient, project rigid motion at the current geometry, and stop when the model has index one and the measured force is inside the tolerance. The force along such a mode stays below the convergence threshold across the whole flat ridge, so the weak-mode continuations and the surrogate order-one escape left the search on the ridge and each round cost a complete stencil. The probes stay out of the training set and only the end point becomes a training row.
- A covariance that fails Cholesky is replaced by 0.5 (C + C^T) and factored once more before it is reported as not positive definite. The retry adds no jitter.
- A failed oracle evaluation at a trial geometry no longer ends `gprd` or `gprn`.
  A raised error (CuH2 "two atoms occupy the same position", a CPMD SCF that does
  not converge) or a non-finite energy or force at a proposed geometry is a
  rejected trial: no training row is kept, the dimer returns to its accepted
  midpoint with a shorter next step, and the band restores its measured images
  and halves its step bound. GP-OIE stencil and certificate targets the oracle
  refuses stay unmeasured and are not requested again. A failure at the start
  geometry or a band endpoint, or more than eight failures in a row, stops the run
  with a message naming it.
- A hyperparameter optimization mode set explicitly on `GaussianProcessRegression` survives `initialize()`. In 0.3.0 `initialize()` re-derived the mode from the profile string and reset it.
- A per-image internal-coordinate chart that becomes undefined at a training row or probe, such as a dihedral over three collinear atoms in a crystal, is dropped for that image instead of stopping the band.
- A periodic NEB takes minimum-image chords for the initial path, the tangent and the spring, and endpoint alignment no longer rotates a periodic cell. Fixed atoms stay on the reactant site.
- A surrogate that has not predicted a new force within tolerance moves each atom by at most one band step, and a measured geometry keeps its oracle force.
- A true-PES exception on a GP trial (for example an SCF failure at a proposed geometry) rejects the trial and restores the last accepted midpoint instead of aborting the process.
- Activating frozen atoms no longer aborts when every frozen atom is already
  active. With all frozen atoms inside the activation distance from the start
  the inactive set is empty, and `ProblemSetUp::activateFrozenAtoms` asserted
  that it never is; the call now reports no change. A dimer search on a system
  with fixed atoms close to the moving ones stopped at that assertion.
- Adaptive pruning keeps every row that is a current band image and the row nearest each image, the support of the trust region the band relaxes under.
- An SCG warm start whose amplitude lies above the MAP log-amplitude barrier is now reported (`GaussianProcessRegression::lastWarmStartInfeasible`) instead of stalling the fit. In 0.3.0 every trial step crossed the barrier and the fit never moved. The dimer re-seeds an attached model's hyperparameters from its own rows when its warm refit reports this.
- An exception that escapes `gprn` or `gprd` no longer aborts the process
  through `std::terminate` with a core dump and, on most launchers, no message.
  The driver prints `gprn: error: <message>` (or `gprd:`) and exits with status 1;
  on more than one rank it ends the job through `MPI_Abort`, since the other
  ranks may wait in a collective the failing rank never reaches.
- An explicit `gprd --curvature-mode` takes effect after the configuration file is loaded, so the command-line value overrides the file.
- An explicit `gprd --report-level` takes precedence over the configuration file, including silent output and detailed fit diagnostics.
- Apply explicit periodic-axis flags before selecting and radius-seeding frozen neighbors, retaining the shared masked lattice during band refreshes and GP configuration updates.
- Canonical tile products, Gram products, Cholesky factors and triangular solves
  use a private compiled Eigen library. Application decompositions retain their
  configured BLAS and LAPACK backend. Supported 64-by-64 products use wider vector
  lanes while preserving the compiled kernel's accumulation order. Partial tiles
  and unsupported processors use compiled Eigen.
- Con files written by `gprn --write-con` and `--trace-con` carry the frame energy again. The energy is set through the readcon builder metadata instead of the header-line argument, which the writer ignores.
- Dimer observation archives preserve the full cell matrix used by the geometry
  loader, including the off-diagonal components of triclinic cells.
- Dimer restarts read seed observations on rank zero and broadcast the rows to
  all participating ranks. A single reader avoids archive lock contention across
  nodes and gives every rank the same observations.
- Distributed GP gradients reuse one covariance inverse with configured block
  sizes, including the fine derivatives used to review tied length scales.
- End a dimer search that cannot progress instead of spinning. A caller's
  oracle-call budget (`AtomicDimer::setMaxOracleCalls`) stops the search
  unconverged with the new `OracleBudget` termination reason; a dimer separation
  that is not positive ends the search at once with `InvalidParameters`, since the
  two images then coincide and every curvature is 0/0; and a run of 30
  consecutive probes that add no distinct observation ends any search, not only a
  burst, with `DegenerateProbe`.
- Frozen atoms are activated against the moving atoms only; a full-frame geometry no longer activates every frozen atom.
- Frozen substrate selection uses minimum-image distances for nearest-neighbour,
  radius activation and radius eviction. The input lattice is installed before
  the initial selection, so atoms across a periodic boundary enter the same local
  environment as their translated images.
- GP training under the reproducible selection, and every SLATE build,
  computes on the 64-row automatic tile (or the configured block) instead of
  the observation stride, which put a 5600-row SLATE trainstep on 7-row
  tiles. The ScaLAPACK library routines keep the stride. Appending rows to a
  cached factor whose order ends inside a tile rebuilds that tile instead of
  refusing the append.
- GP-NEB builds internal-coordinate charts only for image models with enough
  observations to predict. An unchanged anchor and coordinate definition reuse
  the chart across neighborhood refreshes, avoiding duplicate SVDs while keeping
  the same primitive coordinates, periodic cell and local covariance.
- GP-OIE bands no longer replay an outer iteration that cannot change the model. Every oracle measurement enters the training ledger, a staged proposal the ledger lacks is not dropped, a pending climbing-image activation member is bought by the selector, and a band the surrogate cannot move measures where it stands. A hand-off bypass is honoured once per burst, a measured climbing-image step that removes less than a tenth of the excess force leaves the step radius at zero, and a fixed-point exit requires that no oracle call happened in the outer.
- GPNEB, GPNEBSession, and GPDimer take `model_profile` and forward it onto the search. The default is `gprd_zbl`, the profile named by the Baker production board. Pass `None` to leave the library default.
- Hessian symmetrization in saddle searches, curvature models and Laplace approximations evaluates the average (H + H^T)/2 before overwriting the input matrix, so both triangles contribute.
- Hyperparameter refits with `--hyperparameter-objective loo` (and local LOO) no longer reuse the marginal-likelihood gradient in the refit-skip test. In 0.3.0 that gradient is not small at a LOO optimum, so every outer iteration paid a full refit. The test now reads the gradient of the fitted objective, and the capped warm start and refit skip apply only to objectives with a cached curvature model (NLML); LOO refits run the full SCG.
- INLA computes its length-scale domain from distinct geometries instead of repeated energy and gradient rows. Periodic extended systems retain the same distance range with less geometry work and memory.
- In a periodic cell the band GP now cuts pair features at half the shortest lattice-row spacing when no pair cutoff is given, so a pair that crosses the minimum-image boundary no longer turns the predicted forces discontinuously.
- Internal-coordinate charts on linear molecules (HCCH, HCN) threw "internal coordinate angle is collinear" in 0.3.0. A nearly collinear valence angle is now replaced by a pair of linear bends, dihedrals with a collinear inner triple are dropped, and a path topology applies this across every geometry of the path. An angle met exactly collinear at a later query uses the finite one-sided limit of its Jacobian instead of throwing.
- Invalidate fitted posterior factors when the selected frozen environment changes, so global model leases rebuild on retained observations at the fitted hyperparameters.
- Invalidate the dimer's unchanged-fit guard when the likelihood variance
  changes, including noise-floor adjustments and changes between refits.
- Keep the configured optimizer sequence across repeated fits when SCG exhausts its iteration budget, preserving the subset estimator and its failure status.
- Measured dimer escapes use rank zero's trial geometry and acceptance decisions on every process.
  This prevents MPI deadlocks when numerical differences would otherwise send ranks into different oracle and fitting calls.
- Native band searches release their search state before finalizing the
  Message Passing Interface (MPI) runtime. Normal shutdown runs process exit
  handlers, so profilers can write buffered results.
- One refused force call keeps the other geometries measured in the same step.
  The search records the refused geometry and continues on the measurements that returned.
  An acquisition whose every geometry is refused still stops.
- Oracle batches preserve energy and force uncertainty separately and count attempted evaluations when callbacks fail. MPI sharing retains the owner's binary64 values, including signed zero. CUDA requests load the Torch runtime only for engines that use Torch.
- Per-image GP materialization uses the same exact hyperparameter identity as
  the global model. Matching infinite log parameters retain a valid cache,
  while every finite parameter change and every NaN invalidate reuse.
- Periodic GP fitting reuses radial pair geometry when the kernel has a finite cutoff. Energy, gradient and hyperparameter blocks share the same switched pair features.
- Periodic GP-NEB reuses pair derivatives when assembling hyperparameter
  curvature, avoiding repeated reconstruction of coordinate-channel blocks.
  MPI ranks own distinct tiles and replicate their values without floating-point
  reduction, preserving the arithmetic of the single-rank calculation.
- Respect a reduced thread budget when overlapping tile computation with
  communication, even when the pool retains workers from a larger budget.
- Restoring a band also restores its climbing marker and the climbing image's
  measured energy and gradient. The convergence check
  applies the path energy ceiling and reuses measurements at the retained
  geometry. Missing neighboring measurements still require oracle calls.
  An unconverged restore restarts the outer loop so force decisions use the
  restored geometry.
- Retained-data fits print their requested phase summary. Distributed gradient profiles report inverse construction separately from kernel derivatives.
- Reuse the measured dimer midpoint when refining a saddle from its Cartesian
  Hessian. The refinement evaluates the starting geometry only when its saved
  energy or gradient is incomplete or nonfinite.
- SLATE host tasks use the configured numerical thread budget, bounded by CPU affinity. Each task keeps one BLAS worker to avoid nested oversubscription.

  Cholesky inversion uses zero lookahead so panel broadcasts follow dependency order.
- SLATE task teams are capped at the rank's share of its CPU affinity mask:
  the mask divided among the ranks of the node that share it. Unbound ranks
  on one node no longer run more spinning task workers than CPUs, which
  stalled repeated factorizations at six ranks on eight CPUs.
- The C dimer search runs from `gpr_dimer_config_defaults()`. The default
  initial rotation tolerance was 5, outside the accepted (0, pi) radians, and
  every search was refused; it is 0.0873 (5 degrees). The search evaluates the
  starting midpoint instead of reading it as a measured stationary point with
  zero energy and force, takes the reference positions from `R_init` when the
  atoms descriptor has none, and fills the moving and frozen atom sets the
  dimer checks. A NEB search that throws no longer leaks its result.
- The Fortran `bind(C)` `NEBConfig` and `ModelConfig` types match `gpr_neb_config_t` / `gpr_model_config_t`, including `use_zbl_prior_mean` and the layered-chain, trust, ScaLAPACK and L-BFGS fields; in 0.3.0 the layouts differed from the C structs. The public enum constants include GP-OIE, TPE and EMD.
- The GP band and dimer searches give the same answer at every MPI rank count, process grid and `--linalg-threads` count. The distributed Cholesky factor, triangular solves and inverse run as tile-ordered kernels on the block-cyclic layout; every reduction that crosses ranks (log-determinants, traces, the hyperparameter gradient, the diagonal of a covariance, the neighborhood LOO objective) uses an exact accumulator merged by integer addition; the alpha-K mean is contracted in fixed chunks; the shared kernel exponential is evaluated in fixed packets; BLAS and Eigen products run single threaded while the independent tiles of a factorization, solve or panel run on the configured threads.
- The GP-OIE force-posterior readiness ceiling scales with the coordinate count and uses the model's total diagonal regularisation (likelihood variance plus jitter, `GaussianProcessRegression::getPhysicalTotalDiagonalRegularization`). In 0.3.0 a trace summed over every coordinate was held to a per-coordinate bound, so unobserved images stayed unresolved and the band measured one image per outer iteration.
- The Gaussian process nudged elastic band method releases pending acquisitions
  when a contact guard or the oracle refuses the geometry. Refused points remain
  unmeasured. The search tries available targets and reports non-convergence when
  recovery cannot progress.
- The HS-SVD stable basis in 0.3.0 could drop a component that still mattered at the likelihood variance, and silently raised the likelihood variance to sqrt(eps) times the largest eigenvalue when the kernel had a near-null direction. This made reported posterior variances differ from the explicit posterior and from the dense Cholesky backend. A component now leaves the basis only when its squared singular value is below `chop_tol` times the likelihood variance, and the variance floor is the smallest noise double precision can resolve.
- The INLA mode-finder bounds the signal variance by the same data-scaled ceiling as the MAP objective instead of a fixed variance of 2 in standardized units, so fits on targets that span more, such as a solid-state band, no longer pin the amplitude and collapse the length scales.
- The Meson `gpridge_dep` dependency exports the library compile arguments and header dependencies, so Meson consumers build with the same numerical configuration, SIMD baseline and Eigen ownership as the library.
- The NEB length-scale search keeps each scale at least 1/r_bond. The lower edge of that search was a thousandth of the descriptor diameter, and the shortest scale sat on it.
- The `MorokumaExtended` IRC method adapts its step from the linear-model trust ratio (actual over predicted energy reduction); the 0.3.0 guard on the predicted descent never fired.
- The `_core.pyi` type stubs match the 0.3.0 bindings: `DistanceMetricType` lists `MAX_1D_LOG`, `RMSD` and `EMD` (it listed `EUCLIDEAN` and `PERIODIC`), `DebugLevels.DEBUG_L3` and the `INLA_opt` optimizer value are declared, `GPNEBConfig` declares `oie_fixed_point_measured_step`, `oie_fixed_point_reparam` and `oie_hook_reparam`, and `GaussianProcessRegression.set_hyperparameters` takes `observations`, `atoms_config`, `update_sexpat`, `update_const` and `update_prior`.
- The bounded optimizer adjusts displacements that round outside a length-scale
  limit. Trial coordinates remain within their bounds, and the other coordinates
  retain their full steps.
- The climbing marker of the GP band no longer cycles between candidates that
  measure no higher saddle. An image the adjacent-MEP recovery holds at its
  measured source lies off the path and is no longer the climbing candidate
  (19_hnccs: 107 to 92 calls at 4x2 in library mode). A handover between two
  measured images now requires the candidate's predicted saddle energy, its
  measured energy plus the change the surrogate's quadratic model gives along
  its climbing step, to exceed the incumbent's; on a flat ridge both predict
  the same saddle and the measured incumbent keeps the marker
  (12_ethane_h2_abstraction: 136 to 107 calls).
- The distributed TSQR thin SVD in ScaLAPACK builds composes right singular vectors from the Householder factors instead of `A^T U S^-1`. Modes eleven decades below the largest now stay orthonormal to machine precision on one and four ranks; 0.3.0 lost 4e-6 to 8e-6 of orthogonality. The geometry-based training-covariance assembly also records its distributed reduction.
- The first GP dimer tutorial uses a two-atom system with a barrier. A diatomic
  has one internal coordinate and its only first-order saddle is a barrier top;
  the Cu2 example under EMT has none, so the search could not converge. The
  tutorial now defines a double-well pair calculator, converges to the barrier
  top, and documents `termination_reason`.
- The hyperparameter objective gradient assembles derivatives from the training geometry the same way at every entry point, so fits with tied length scales are consistent.
- The iterative GP solve verifies convergence against an explicit matrix-vector product and restarts when the recursive residual understates the remaining error. Reported residuals now describe the returned solution.
- The reported posterior variance now carries the leave-one-out calibration factor on every backend. In 0.3.0 only the HS-SVD path applied it, so the dense Cholesky backend reported variances differing by that factor. `gpr::looVarianceCalibrationFactor` computes it for both, and the dense backend also reports it on the single-rank ScaLAPACK path.
- The terminal saddle check reduces its finite-difference step when uncertainty in the measured weak subspace prevents an index decision. It includes uncertainty in cross terms and reuses stored gradients. The search and independent validator use the same rule and retain the full physical space.
- The terminal saddle check requires a resolved negative mode and a positive
  lower bound for its vibrational complement.
  Directional error bounds retain coupling between candidate negative modes, so
  error on a stiffer mode cannot mask a resolved second negative direction.
  An unresolved Cartesian stencil returns failure.

  When the positive bound is unresolved, a second comparison uses the weak
  block's eigenbasis and the same measured gradients.
  The transformed error envelope includes every coupling to the resolved
  complement and an allowance for the rotation's Gram defect.
  The larger valid lower bound determines whether the positive restriction
  is resolved, conditional on the measured finite-difference error estimates.
- The training-kernel geometry cache grew with configurations squared times dimensions squared (15 GB at 225 rows of a 22-degree-of-freedom system in 0.3.0) and exhausted memory on large problems. It is now streamed when it would not fit half of the available physical memory: each derivative block is rebuilt from the factored inverse distances and their Jacobians as a consumer reads it.
- The transposed Cholesky factor used by the reproducible back substitutions no
  longer holds a second copy of the factor's share in flight: tiles move between
  each pair of ranks in batches of at most 128 MiB, so the workspace is the
  transpose plus two batches. A solve at n = 93000 on four ranks of a 188 GB node,
  which paged to swap until it was cancelled, now fits. Before the transpose or
  the inverse is allocated, it is compared with the rank's share of the node's
  available memory, and a shortfall stops the run with the memory needed and
  available per rank instead of an OOM kill.
  Invalidating the cached factor, transpose or inverse returns its storage, so a
  refactorization no longer holds the previous factor and transpose beside the new
  covariance.
- Unset Cap'n Proto fields in a `--config` file load as the `gprn` command-line defaults (TPE acquisition, principled nugget on, length-scale prior on, spring constant 5.0, condition-driven MMF inner iterations). In 0.3.0 they loaded different schema defaults, for example `imspe` acquisition and principled nugget off.
- Use the same solve-based trace for GP fit curvature at every ScaLAPACK rank
  count. Switching between inverse contraction and triangular solves changed
  optimizer steps when the process count changed.
- While any image is above the force tolerance, a fully measured band takes one step along its oracle force and then waits to be measured again. One accurate probe does not reopen a long surrogate walk.
- `--linalg-mode library` no longer faults when a rank's share of the covariance
  exceeds 2^31 - 1 entries, as at n = 100000 on four ranks. LP64 ScaLAPACK forms
  local offsets in 32-bit integers; the factorization, substitutions and inverses
  of such an order run on the tile kernels, which index in 64 bits, and the root
  rank prints one line naming the routine, order and grid. Eigensolvers and SVDs
  of such an order stop with an error before any work. Redistribution between
  the root and the grid packs panels by hand, and the transposed factor moves
  with 64-bit counts.
- `--molecular-rigid-motion true` removes overall translation and rotation from
  the tangents, spring lengths, forces and trial steps of a molecular NEB path
  without reassigning atoms. Fixed atoms and periodic cells retain their
  physical frame, and the policy is off unless requested, so the publication
  protocols keep their bands.
- `GPDimer.run` now runs with the dimer settings `gprd` uses
  (`canonical_dimer_parameters()`: separation, rotation and translation methods,
  tolerances, phase limits), takes `fmax` as the force criterion and `steps` as
  the outer-iteration limit, and accepts `max_oracle_calls`. It built its
  parameters from `default_parameters()` alone, which leaves the dimer separation
  and every tolerance at zero, so the images coincided, the curvature was NaN and
  the outer loop never ended. `termination_reason` names why a run stopped, and
  `AtomicDimer.execute` raises `ValueError` for a non-positive `dimer_sep`.
- `GPNEB.write_con` preserves atom identities, isotope masses, fixed directions,
  periodic flags and each image's cell through the readcon ASE adapter. Export
  does not call the calculator or label an arbitrary potential as metatomic.
- `default_parameters()` carries the dimer settings `gprd` runs with (separation,
  rotation and translation methods, tolerances, phase limits) instead of zeros,
  as its docstring always claimed, so `preset_parameters()` and a hand-built
  `run_dimer` call define a dimer. The C API's `gpr_dimer_search` returns
  `GPR_ERR_INVALID_ARG` for a config whose `dimer_sep` is not positive (one that
  skipped `gpr_dimer_config_defaults()`) instead of running with coincident
  images.
- `gpr_backend_name()` returns `"stdpar"` on builds configured with `linalg_backend=stdpar`; in 0.3.0 it returned `"eigen"`. The C header lists `slate` and `stdpar` among the reported names.
- `gprd` no longer places `/usr/lib` ahead of the pixi OpenMPI in `DT_RPATH`, so `libmpi.so.40` resolves to the environment copy without `LD_PRELOAD`.
- `gprn --dump-cli-args` prints the resolved configuration without `--reactant` and `--product`; the usage check no longer rejects it.
- `gprn --gp-model-profile chemgp` and `gprd_zbl` now turn off the per-image local-expert GP tier and its neighbourhood-refit maintenance. In 0.3.0 the local tier stayed active under these profiles, so predictions, band gradients and trust envelopes mixed local and global posteriors.
- `gprn --help` and `docs/cli_reference.md` now state that `--nimages N` counts intermediate images, so `--nimages 8` builds 10 images including both endpoints. They also state that `--kappa-max 0` (or <=1) selects the principled default under `--principled-nugget`; `--principled-nugget false` turns the nugget and cap off.
- `gprn --hyperparameter-objective` named on the command line now survives `--gp-model-profile`. In 0.3.0 the classic profiles (`gprd_zbl`, `chemgp`) reset the objective to NLML, so `--gp-model-profile gprd_zbl --hyperparameter-objective loo` fitted NLML while reporting LOO. The run log states the effective objective and where it came from.
- `runOCINEBRefined` carries the coarse attempt's training set into the refined session instead of starting empty, restoring endpoints and coincident rows rather than re-purchasing them; whole-band "restore best climb" refreshes reuse rows already held at those positions. The returned result folds in every earlier attempt's call breakdown, outer iterations and refits (`OCINEBResult::refinements` counts the doublings), so the oracle-call ledger no longer shows an unexplained `transition=` remainder.


## [0.3.0](https://github.com/TheochemUI/gpridge/tree/v0.3.0) - 2026-07-24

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


## [0.2.0] - 2026-03-17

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


## Era: GP-NEB and EMD Trust Metric - 2026-03 (pre-0.2.0)

Work in `archive/dbcsr-precision-matrix-2026-03-26` and the common ancestor with the
Laplace archive. This era reworked the library for GP-NEB and the one-image-evaluated
(OIE) acquisition strategies published in ChemPhysChem (doi:10.1002/cphc.202500730),
introduced the earth mover's distance as the trust metric (replacing the Koistinen 2017
max_1d_log), added support for the eOn .con file format, and explored distributed
sparse backends. Key additions:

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
