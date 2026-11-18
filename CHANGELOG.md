# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project uses [towncrier](https://towncrier.readthedocs.io/) for
changelog management.

The C++ library dates from June 2020. The oldest entry below is 0.2.0
(2026-03-17); the earlier history is in `docs/orgmode/explanation/history.org`.

<!-- towncrier release notes start -->

## [0.7.0](https://github.com/TheochemUI/gpridge/tree/v0.7.0) - 2026-11-18

### Added

- Kokkos GP models retain an owned device factor across posterior queries. Combined covariance solves keep their intermediate on the device, and variance queries return only the column norms. A native benchmark reports operation times and transfer counts for host, stateless, mutable-workspace and immutable-factor routes.
- Python engine oracles connect ASE calculators, live LAMMPS instances and OpenMM contexts to GP band and dimer searches. A PLUMED wrapper adds static bias energies and forces, and a GROMACS quantity adapter converts results supplied by an evaluator.
- The custom EasyBuild easyblock checks installed headers, CMake/pkg-config metadata and the exported C ABI. The tagged-source generator selects it explicitly and records the choice with source and recipe checksums.
- Added Spack packaging updates for gpridge (latest tagged release and `develop`, Fortran/Python/rgpot/UMA/Kokkos variants, and seven install tests), updated companion recipes including `ira@2.2.0`, and Spack installation documentation (`docs/orgmode/howto/spack.org`).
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
- R and Julia packages call the C API in `gpr/capi/gpr_optim_c.h`.
  The R package is `r/gpridge` and the Julia package is `julia/GPRidge.jl`.
  Neither package reimplements the solvers.
- The band report carries `certified`, `index` and `n_certificate_calls` in the C API and the Fortran binding.
  `n_certificate_calls` counts the index certificate and is not part of the search count `oracle_calls_to_convergence`.
  `gpr_neb_request_index_certificate` asks the next search on the thread to run it.
- The local band is a C entry, `gpr_neb_search_local`, with the same opaque result handle as the other band searches.
  A failure leaves its reason in `gpr_last_error_message`.
  Fortran `gpr_neb_search_local` and Python `gpr_optim.neb.search_local` call that path, and `GPR_NEB_GP_LOCAL` names the mode.
- The periodic local band mode runs from Python.
  `NEBMode.GP_LOCAL` and the `gp_local_*` options, the cell, the fixed atoms and the convergence force norm are fields of `GPNEBConfig`, and `gpr_optim.GPLocalBand` takes two ASE endpoints with `FixAtoms` constraints and a calculator.
  On the Pt(111) heptamer pair of the periodic example with ASE's Morse calculator it converges in 20 calls against 442 for the true-force band, with barriers 1.6e-5 eV apart.
- The periodic local band runs from C and Fortran.
  `gpr_neb_search_periodic` and `gpr_neb_search_periodic_potential` take the same handle as the other band entries, `gpr_periodic_band_config_defaults` is the `GPLocalBand` record (uniform springs, a linear path, the whole band under the force tolerance), and the local knobs stay on `gpr_local_band_config_t`.
  The search does not certify; `gpr_neb_request_index_certificate` does, and the report's `certified`, `index` and `n_certificate_calls` record it.
  On the Pt(111) heptamer pair the C and Fortran bands match the Python path.
- `--potential cp2k` reaches CP2K Quickstep through `libcp2k_engine.so`, built with `-Duse_capnp=true`. The plugin hands `CP2KParams` to rgpot's `CP2KPot`, which loads the libcp2k shim `libcp2kc_rgpot.so`. The default deck is PBE with DZVP-MOLOPT-SR-GTH and GTH-PBE at 650/70 Ry, unrestricted, with OT and an outer SCF loop; `--cp2k-eps-scf` (default 1e-9) and `--cp2k-max-scf` (default 30) set its convergence, and a `cp2k` arm of `--potential-config` replaces it. `-Duse_cp2k=enabled` registers `test_cp2k_engine`, a diamond Si8 single point through the arm.
- `python/gpr_optim/instanton` and the drivers in `bench/instanton_gp` add a spectral instanton for thermal rate constants.
  The orbit is a cosine series.
  Newton's method solves the projected Galerkin residual at Clenshaw-Curtis nodes.
  ln κ comes from five-point Hessians through a dense Hill section.
  A Sexpat surrogate can supply the Newton curvature.
  Every trial step is still evaluated with true gradients at every node.
  `bench/instanton_gp/run10_case.py` certifies ln κ of malonaldehyde with GFN2-xTB at 100 K against the error budget of a half-ring bead instanton (`bench/instanton_gp/reference_ladder.py`).
  The wheel installs the instanton package and its bead and spectral subpackages.

- C ABI 1.11 adds `gpr_model_train_checked`, `gpr_model_update_checked`, `gpr_model_predict_checked`, `gpr_model_predict_variance_checked`, `gpr_model_predict_full_checked` and `gpr_model_predict_batch_checked`. Each takes the length of every caller buffer and returns `GPR_ERR_INVALID_ARG`, naming the buffer, for one that is too short; no existing declaration or struct layout changes. The `ForceFn` third argument, `gpr_force_fn` and the Fortran `gpr_force_interface` call it `energy_noise_rms`, which is what it always held (a standard deviation, not a variance).
- C ABI 1.12 adds `gpr_model_predict_hessian_action_checked`, `gpr_model_prediction_supported` and `gpr_model_prediction_supported_checked`. Fortran `GPModel` exposes the checked Hessian action and the model's kernel-support query; a refused buffer extent leaves its output untouched.
- Production Scheme II CUDA launch sizes can be compared with Kernel Tuner while checking every result against the CPU reference. The GPU and performance guides distinguish oracle offload, matrix products, dense solves and approximate GP inference.
- Added a public development quick reference, `codemeta.json` generated from `CITATION.cff` via `cffconvert`, build-time `llms.txt` and `llms-full.txt` generation, `robots.txt`, OpenGraph and Twitter card metadata with a `1200x630` social card rendered from `assets/branding/gpridge-saddle-logo.svg`, `schema.org` `SoftwareSourceCode` JSON-LD on the documentation index, and completed package metadata across `pyproject.toml`, Meson/`pkg-config`, `fpm.toml`, `Cargo.toml`, `Project.toml`, and `r/gpridge/DESCRIPTION`.
- The native EasyBuild recipe supports the cuSOLVER backend with a CUDA runtime module and an allocation-local CUDA cache.

### Developer

- The ASE and eOn example records the Cap'n Proto rejection of a 16-byte zero-filled engine config: the blob is read as a `GprParams` message and has no root pointer. A build without that schema still reports that the blob is neither a gate nor a size it understands.
- The example runner `scripts/run_doc_examples.py` now covers `README.org`, `python/README.org`, `CONTRIBUTING.org`, `schema/readme.org`, the verification notes and the Markdown pages as well as `docs/orgmode`, and runs Rust blocks. A `#+DOC_OUTPUT:` listing before an output block is asserted against what the block before it prints, with numbers compared to the precision they show and placeholders (`<s>`, `<n>`, `<version>`) for machine-dependent values. `--prefix` links the C and Fortran blocks against an installed `gpr_optim.pc`, `--inventory` and `--coverage` report every block and every uncovered file, and `scripts/ci_docs_tests.sh` (`pixi run -e python docs-tests`) runs the lint, the meson `docs` suite, the installed-library run and the pytest suites. The docstring `Example::` blocks of `gpr_optim` run under pytest with EMT standing in for the exported model. Stale listings were corrected: the CuH2 example, the dimer observer counts, the `gpr_optim` parameter error text, the C++ reference ABI number and the missing `wall_clock_limit` and `uncertified_force_stop` rows of the Python termination table.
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

- Kokkos CUDA builds use RUNPATH with supported Linux linkers so the GPU runtime environment can select the installed driver ahead of toolkit stubs used during CPU-node compilation.
- Kokkos device selection reads the installed CMake device and vendor BLAS metadata. CUDA dependencies stay on the device translation units, while GP callers compile with the host C++ compiler.
- The Kokkos backend uses status-returning cuSOLVER and rocSOLVER Cholesky on CUDA and HIP, retaining the GP jitter retry for non-positive covariance matrices. Vector solves use the portable matrix triangular-solve interface.
- Pair-spline neighbor lists reuse pairs with unchanged endpoints and recompute pairs touching changed atoms. Periodic-motion checks compare their energies, gradients and Hessians with fresh lists.
- Search drivers check `--max-wall-seconds` between surrogate, hyperparameter, dimer and IRC steps and before oracle calls. Expiry reports the `wall-clock limit` stop reason, prints `wall-clock limit reached`, and retains measured search results. MPI participants agree the stop decision at shared phase boundaries; an expired band with unmeasured endpoints reports undefined barriers.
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
- A build with `b_sanitize` now writes the same `-fsanitize=` list into the `Libs` field of `gpr_optim.pc`.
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
  `#include <gpr_optim/GPNEB.h>` resolves against an installed prefix.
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
  `gpr_optim.pc` gives `includedir` and `libdir` relative to its own directory.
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
  `gpr_optim.pc`.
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
  `libgpr_optim`, `_core` has an `$ORIGIN` build RPATH for the packaged library,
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
  `gpr_optim.pc` pkg-config file is installed, and `abi/gpr_optim_c.symbols`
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
- Meson option `use_rgmin` and CMake option `GPR_OPTIM_USE_RGMIN` build GP hyperparameter fitting and dimer steps on rgmin; builds without it keep the built-in solvers. Meson and CMake refuse an rgmin whose header declares a major other than 1 or a minor below 28 and name the required and found versions, and the first rgmin call at run time compares the compiled-in ABI stamp with the library and raises an error naming both. The installation guide states the required ABI.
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
- The C API adds `gpr_potential_from_force_with_uncertainty`, so C callers can wrap a force-with-uncertainty function as a potential. Python adds `PotentialWrapper.from_rgpot` and `gpr_optim.from_rgpot`, which accept either a real `rgpot::PotentialBase` object or a plain callable.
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
  instead of the surrogate perpendicular force. Both need the library
  path, from `--rgsaddle-library` or, when the flag is absent, from the
  `RGSADDLE_LIBRARY` environment variable.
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
- `gprn --neb-band-engine <kind>` selects the inner-band stepper: `rg-lbfgs` (the default when rgmin is linked), `rg-fire` (rgmin FIRE2), `rg-saddle` (rgsaddle band session, needs `--rgsaddle-library FILE`), `rg-saddle-rtr` (Riemannian trust region, trust radius from `--neb-lbfgs-max-move`) or `internal-lbfgs` (the built-in stepper, the default without rgmin). Unknown kinds exit 1 and list the valid values. `rg-saddle` also works in builds without rgmin; `rg-lbfgs` and `rg-fire` need it. Python exposes the choice as `BandEngineKind`.
- `gprn --potential cpmd` builds `libcpmd_engine.so` when `-Duse_capnp=true`. The plugin hands CPMDParams to CPMDPot, and CPMDPot loads `libcpmdc.so`. The deck is a 14 angstrom cube.
- `gprn --rgsaddle-library FILE` loads librgsaddle and tests the converged saddle for index 1 with a lowest-mode session on the true surface; `--index-test lanczos|dimer` picks the mode finder (default `lanczos`). `--rgsaddle-refine true` refines the band maximum with a partitioned rational function optimisation, and `--sella-min true` settles the result with SellaMin. `--rg-minmode-dimer true` (OCINEB option, default false) runs the climbing-image burst with the Dimer minimum-mode finder instead of the built-in `AtomicDimer`; Python binds it as `OCINEBConfig.rg_minmode_dimer` and `GPNEBConfig.rgsaddle_library`, and the Cap'n Proto config carries it as `rgMinmodeDimer`.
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
- gpr_optim compares the C ABI stamp of the loaded readcon-core library, and of the loaded readcon-db library, with the stamp in the header it was built against. The check runs before the first frame is read or written and before an observation archive or trace corpus opens, and a mismatch fails with both stamps named. A `static_assert` repeats the major and minor test at compile time.
- gpr_optim compares the rgpot-core C ABI stamp of the loaded rgpot library with the header it was built against before the first rgpot potential is built, and fails with both stamps named on a mismatch. Meson and CMake reject an `rgpot.h` that does not declare major 1 and a stamp, and a `static_assert` repeats the test at compile time. The installation guide lists what the stamp covers and what it does not. `gprd` and `gprn` print a `[startup] abi` line per checked library, in the format of the `[startup] engine` line (library, header stamp, loaded stamp, status verified or UNVERIFIED), `gprn --dump-cli-args` repeats them, and a configuration without the rgpot-core header warns at configure time and reports rgpot-core as UNVERIFIED.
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
- `gpr_optim.gp.GaussianProcess` accepts partly periodic cells, such as a slab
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
- The Meson `gpr_optim_dep` dependency exports the library compile arguments and header dependencies, so Meson consumers build with the same numerical configuration, SIMD baseline and Eigen ownership as the library.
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


## [0.2.0](https://github.com/TheochemUI/gpridge/tree/v0.2.0) - 2026-03-17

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
