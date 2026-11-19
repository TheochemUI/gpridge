# Swappable dense linear algebra: inventory, backend concept, residency

Measured against develop `749c0c58d` (rc.21 `3cf696765`, the Kokkos GPU
factorization and device-compilation commits up to `448f203cd`, the
retained-factor workspace and combined covariance solves, the immutable
`KokkosFactor`, and the device-owned dense and molecular posteriors with
joint-kernel assembly that follow). The default build's arithmetic is not
touched by anything described as "implemented" below.

## 1. What already exists

`gpr/linalg/Backend.h` declares ten free functions in `gpr::linalg` that the
selected backend header defines at compile time (`-Dlinalg_backend=`):

| Backend (macro)            | Header               | Library                         | Operands |
|----------------------------|----------------------|---------------------------------|----------|
| eigen (default)            | `EigenBackend.h` + `DenseFactorOperations.h` | Eigen kernels, `TrainingCholesky` panels, OpenMP `TeamFactor` | host `EigenMatrix` |
| cholmod `GPR_LINALG_CHOLMOD`   | `CholmodBackend.h`   | CHOLMOD + Eigen            | host |
| stdpar `GPR_LINALG_STDPAR`     | `StdParBackend.h`    | LAPACKE/CBLAS + TBB        | host |
| kokkos `GPR_LINALG_KOKKOS`     | `KokkosBackend.h` (declarations), `KokkosBackend.cpp` (`.cu` twin on CUDA), `KokkosFactor.h` | Kokkos, KokkosKernels BLAS, cuSOLVER/rocSOLVER potrf | host in, host out for the free functions; `KokkosWorkspace` (one per `BackendContext`) and the immutable `KokkosFactor` keep the physical factor in execution memory between solves; `KokkosMolecularPosterior` keeps descriptors, covariance, factor and coefficients in execution memory |
| cusolver `GPR_LINALG_CUSOLVER` | `CusolverBackend.h`  | cuSOLVER/cuBLAS via gpulite | host in, host out |
| scalapack `GPR_LINALG_SCALAPACK` | `ScalapackBackend.h` + `DistributedState.h` | MPI, BLACS, ScaLAPACK, canonical tile kernels | block-cyclic host buffers |
| slate `GPR_LINALG_SLATE` (+SCALAPACK) | `SlateBackend.h` -> `ScalapackBackend.h`, `SlateKernels.cpp` | SLATE kernels on ScaLAPACK descriptors | same as scalapack |

The operation set (local backends): `cholesky(C, L)`, `cholesky_rank_update`,
`forward_solve`, `back_solve`, `forward_solve_mat`, `back_solve_mat`,
`forward_solve_mat_colwise_squared_norm`, `cholesky_inverse`,
`trace_product`, `log_det_cholesky`. `BackendContext` wraps them per
posterior and adds the distributed-only members (about 25) under
`GPR_LINALG_SCALAPACK`, and, on every backend, the combined
`solve_covariance` and `solve_covariance_mat` (L L^T solves; Kokkos fuses the
two triangular solves on the device, the others compose the two free
functions).

There is no ROCm code in the tree other than the Kokkos HIP branches of
`KokkosFactor.h` (rocSOLVER) and `KokkosBackend.cpp` (rocBLAS triangular
solve) and a mention in `gemmul8`. Device code is compiled in one place: the
Kokkos installation's CUDA, HIP or host compiler builds `KokkosBackend.cpp`
(through `KokkosBackend.cu` on CUDA), and the rest of the library sees only
host Eigen buffers, so `KokkosBackend.h` carries no Kokkos types. The
stateless free functions copy every operand into a view and back on every
call. `KokkosWorkspace` uploads a factor once, reuses it while the supplied
factor is bit-identical to its host witness, uploads each right-hand side
once and downloads only the final solution (or, for variances, the column
norms); `KokkosTransferStats` counts the bytes. `KokkosFactor` copies one
immutable factor into owned storage and needs no host witness afterwards. Through
the free functions and the workspace, operands and results are still host
matrices and `cholesky` downloads its factor; the device-owned posteriors of
section 6 do not have that limit.

## 2. Inventory of dense linear algebra

"Via backend" means the call reaches the selected `gpr::linalg` backend (or
`BackendContext`) and a new local backend would be picked up. "Bypass" means
Eigen or LAPACK is called directly and a backend swap does not reach it.

### 2.1 Gram and kernel-block assembly

| Operation | Where | Types | Route |
|---|---|---|---|
| Training Gram, energy/force/Hessian blocks | `ml/gp/CovarianceAssembly.cpp`: `evaluateTrainingCovarianceMatrix` (1874), `...FromGeometry` (2206), `...InFactorOrder` (2335), `evaluateCovarianceMatrix` (2482) | Eigen col-major, covariance classes fill blocks | host; no backend |
| Cross covariance K* | `evaluateTrainingCrossCovarianceInFactorOrder` (2423), `trainingCrossCovarianceInFactorRows` (2470), `assembleCrossCovarianceDistributed` (2511) | Eigen / BLACS buffers | host; distributed variant writes block-cyclic buffers |
| Stationary kernel block | `covariance_functions/SexpatCF.cpp` (`calculateCovarianceMatrix`, `calculateTrainingCovarianceMatrix`, directional and derivative variants, OpenMP at 2230), `SexpatCFHwy.cpp` (Highway) | Eigen, flat loops | host SIMD/OpenMP |
| Hyperparameter derivative blocks dK/dtheta | `contractActiveCovarianceDerivatives` (CovarianceAssembly.cpp:2047), `assembleCompositeJointCovarianceDerivatives` (1111) | Eigen | host |
| Species-environment blocks | `covariance_functions/SpeciesEnvironmentKernel.cpp`, flat work items in `EnvironmentKernelWork.h`, executed by `linalg/EnvironmentGpuExecutor` (dlopen stdpar GPU, `EnvironmentStdparGpu.cpp`) | flat arrays, one writer per entry | device (stdpar) or host work items |
| Other kernels | `Matern52`, `ConditionedKernel`, `ManifoldEnergyForceKernel`, `AdditivePairKernel`, `GeodesicHeatEnergyForceKernel`, `PairLocalKernel` | Eigen, virtual dispatch, per-class state | host |
| Distances | `auxiliary/Distance.cpp` (5 OpenMP regions) | raw loops | host |

### 2.2 Cholesky, appends, rank updates

| Operation | Where | Types | Route |
|---|---|---|---|
| Factor | `backend().cholesky` at `EnergyGradient.cpp:750,934`; `Decompose.cpp: decomposeCovarianceMatrix` (2883); `ScalarGaussianProcess.h:78`; `LaplaceINLA.cpp:359` (workspace) | `EigenMatrix` | via backend |
| Factor, distributed | `Decompose.cpp: decomposeCovarianceMatrixScalapack` (2274), `cholesky_distributed`, canonical tile `potrfLower` | BLACS buffers, `DistributedState::cache_L` host `std::vector<double>` | via backend (scalapack/slate) |
| Rank-one update | `BackendContext::cholesky_rank_update` -> `CholeskyUpdate.h` Givens `rank_one_update_lower`; `EnergyGradient.cpp:751,935`, `Decompose.cpp:2724` | `EigenMatrix`, `std::fma` | via backend |
| Border append (serial) | `Decompose.cpp: try_serial_append` (~2948-3074), `trainingFactorAppendable` (2782): Eigen `solveInPlace` of the border, `long double` Schur accumulation | Eigen | bypass |
| Block append (distributed) | `Decompose.cpp attempt_append` (2528-2690): canonical tile extension or `slate_kernels::rank_block_cholesky_append_lower` or `pdpotrf_` | BLACS buffers | via scalapack/slate |
| Local small factors | `neb/LocalGP.cpp:219,356`, `neb/GPNEB.cpp` (far-field `LLT`, 18037+), `neb/SubstrateFactor.h`, `AtomicDimer.cpp:3126` | `Eigen::LLT` | bypass |

### 2.3 Triangular solves, GEMM/GEMV, inverse, trace, log determinant

| Operation | Where | Route |
|---|---|---|
| Solve L x = b, L^T x = b | `forward_solve`/`back_solve` (ScalarGaussianProcess, StudentTProcessRegression:91, LaplaceINLA:364) | via backend |
| Matrix RHS | `Variance.cpp:38 subtractCholeskyCrossCovariance` (47-58), `ActivePosterior.cpp:819` (824-835), `Optimize.cpp:4016,4024`, `LaplaceINLA.cpp:366` | via `BackendContext` |
| Solve in place | `Variance.cpp:1457`, `Optimize.cpp:4018,4031,4094`, `Decompose.cpp:2260,3033`, `ConditionedKernel.cpp:102,629`, `ConditionalPosterior.h:375` | bypass |
| Inverse, diagonal of C^-1 | `cholesky_inverse`; `Hessian.cpp:271,532` pass `invC` | via backend; distributed `cholesky_inverse_diagonal_distributed`, cached inverse in `DistributedState` |
| Trace products | `Hessian.cpp:210,259,271,527,532` (`trace_product`) | via backend |
| Log determinant | `StudentTProcessRegression.cpp:43`, evidence code | via backend |
| GEMM/GEMV | Eigen `*`, `noalias()`: SexpatCF (15), LaplacePosterior (14), SpeciesEnvironmentKernel (12), Variance (11), Decompose (11), CovarianceAssembly (11), PairLocalKernel (9), AtomicInducingPosterior (7); `linalg/TileProduct.h`, `CutlassGemm`, Ozaki/Scheme II/`gemmul8` for training products | bypass, except distributed `distributed_gemm_nn` |

### 2.4 HS-SVD, eigendecomposition

| Operation | Where | Types | Route |
|---|---|---|---|
| HS-SVD of the stable basis | `ml/gp/StableBasis.cpp`: `BDCSVD` at 679, 726, 1496, 1656, 1962, 2067, 2169, 2329; randomized path (StableBasis.h:254) | `Eigen::MatrixXd` | bypass |
| Distributed SVD | `distributed_thin_svd`, `_colblock`, `_tsqr` (BackendContext) | BLACS | scalapack/slate |
| Large symmetric eigen (HS-SVD kernel, N x N) | `StableBasis.cpp`: `LapackRrrLib` dsyevr (35-510, driver dsyevr/dsyevd), `SelfAdjointEigenSolver` (960, 1049, 1292, 1407, 1566); `linalg/TwoStageEigen.cpp` dsbevd; `linalg/CusolverEigh.cpp` cuSOLVER eigh | LAPACK, cuSOLVER | bypass (own dispatch) |
| Distributed eigen | `distributed_symmetric_eigen` (pdsyevd or `slate_kernels::heev_lower`) | BLACS | scalapack/slate |
| Small dense (k x k, 3N x 3N) | `RayleighRitz.h:163`, `ArrowheadEigen.cpp:341`, `optimization/*Curvature*`, `quantum/*`, `neb/VibrationalIndexGate`, `ml/LaplaceINLA.cpp:92,260`, `BayesianModelAveraging.cpp:82`, `ARDGridSearch.cpp:95`, `IterGP.cpp:64` | `Eigen::SelfAdjointEigenSolver` | bypass, host by design |

### 2.5 Variance, HVP, hyperparameter gradients

| Operation | Where | Backend ops it uses |
|---|---|---|
| Predictive variance | `Variance.cpp: calculateVariance` (304), `calculateCholeskyPosteriorCovarianceDistributed` (949), `calculateVarianceLocal` (1440), `ActivePosterior.cpp` (2686-3014), `Predict.cpp: calculateVarianceBatch` (993), HS-SVD variants in `Decompose.cpp` (1977, 2209) | `forward_solve_mat`, `back_solve_mat`, `forward_solve_mat_colwise_squared_norm`, Eigen GEMM, distributed bilinear solves |
| Mean prediction | `Predict.cpp: calculateMeanPrediction` (558), `calculatePosteriorMeanPrediction` (147) | solves with cached alpha, GEMV |
| Mean HVP | `ActivePosterior.cpp: calculateMeanHessianVectorDispatched` (2555), `Decompose.cpp: calculateMeanHessianVectorHssvd` (1064, 1448, 1513, 1600), `...Dual` (1347, 1655) | GEMV, solves with cached factor or basis |
| Hessian assembly | `Hessian.cpp: assembleExactHessian` (282), `assembleHessianInDirections` (295), `...LocalDense` (635) | `trace_product`, GEMM |
| Hyperparameter gradient | `EnergyGradient.cpp: evaluateGradientAfterEnergy` (393), `...FromGeometry` (1061), `KrylovObjective.cpp` (154), `Optimize.cpp` objective paths | factor, `cholesky_inverse`, `trace_product`, dK/dtheta contraction, ordered/exact sums under MPI |

### 2.6 Summary of coupling

About 30 sites call a backend operation outside `gpr/linalg`; `BackendContext`
wraps the same set. The GP core also holds roughly 200 `GPR_LINALG_SCALAPACK`
blocks (SLATE agent's count) and 55 `distributed()` calls. Everything else
dense is Eigen or direct LAPACK. A backend interface that covers only the ten
free functions reaches the factor, the matrix-RHS solves, the trace products
and the log determinant. It does not reach assembly, GEMM, HS-SVD, the large
eigensolvers, or the serial append.
### 2.7 Independent survey of assembly, spectral code and the backend layer

Three read-only surveys, written after the inventory above, agree with it and
add the detail below.

Assembly orchestration and kernels (all host unless stated; one owner per
block, so `disjoint_sum_bcast` replicates the matrix under MPI):

| Layer | Functions | Notes |
|---|---|---|
| Orchestration | `CovarianceAssembly.cpp`: `assemblePairLocalCovariance`, `assembleSexpatCovFromGeometry`, `assembleCompositeJoint*`, `evaluateTrainingCovarianceMatrix`; `linalg/CollectiveAssembly.h: assembleCollectively` | tile placement by `LocalExecutor`, disjoint tile ownership; contractions use `CompensatedSum` with a fixed tile order |
| `SexpatCF` | `buildCrossBlockGeometry`, `buildSharedKernel` (`parallelFor` over disjoint chunks, padded `exp` packets), `evaluateCrossBlockGeometry` (E-E, E-G from D1, G-G from D1, D2, D12), `calculateGradOfCovMatrix*`, directional variants, `SexpatCFHwy.cpp` | Highway and scalar `exp` can differ in the last bit; OpenMP on dK only inside the local-oracle scope |
| `KernelOperator` compositions | `SexpatOperator` (long double accumulation), `ManifoldEnergyForceKernel::visitJointEnergyGradientCovariance`, `AdditivePairKernel::configurationPairBlocks`, `SpeciesEnvironmentKernel::environmentBlocks` and `assemblePairs`, `ConditionedKernel` (Schur through ScaLAPACK or Cholesky) | virtual `covarianceBlock`, chart evaluation, species hash maps stay on the host |
| Pair-local tiles | `PairLocalKernel.cpp: TileEvaluator::prepare, tile, directional, contract` | `(dof+1)^2` tiles from a pair list and weights; `exp(-s_t)` and outer products; the cheapest next device port |
| Geometry | `auxiliary/Distance.cpp` (OpenMP above 4096 rows, Highway inner loops), `Gradient.cpp`, `InternalCoordinates.cpp` charts | pair enumeration, PBC, rotations and charts are host preprocessing |
| Parallel runtimes | `LocalExecutor.h` (`std::execution::par` or OpenMP), `TileParallel.h` (work stealing, disjoint writes), `EnvironmentGpuExecutor` (dlopen stdpar), `StdParBackend.h` | every one writes disjoint output, which is why none changes a bit with the thread count |

Port order by isolation: (1) `EnvironmentKernelWork` (done in
`EnvironmentKokkosAssembly`); (2) `TileEvaluator::tile` on structure-of-arrays
inputs; (3) the `visitJointEnergyGradientCovariance` emit loop after the chart
points are packed; (4) batched `exp(-q/2)` on distance tiles; (5)
`evaluateCrossBlockGeometry` over uploaded geometry. Orchestrators, descriptor
length scales, MPI and `ConditionedKernel` stay.

HS-SVD, eigendecomposition and SVD, by size:

| Size | Sites | Solver | Route |
|---|---|---|---|
| Thin SVD of the design, `nobs x N` | `StableBasis1D::factorize`, `StableBasisND::factorizeGPCartesian`, the randomized range finder, `factorizeKernelAppend`, `affineSpanBasis` | `BDCSVD`, `HouseholderQR` | bypass; `factorizeGPCartesianDistributed` goes through `distributed_thin_svd_tsqr` (`pdgesvd_` variants exist and the TSQR path is the one used) |
| Dual-kernel eigen, order n | `factorizeKernel`, `factorizeKernelDistributed`, `factorizeKernelLapackRrr`, `factorizeNoisyKernel*`, `factorizeKernelAppend` | `dsyevr`, `CusolverEigh`, `TeamEigen`, `pdsyev*`, SLATE `heev`, `SelfAdjointEigenSolver` fallback | own dispatch chain (`fastAllEigenpairs`, `dispatchAllEigenpairs`) |
| Hyperparameter and Laplace spectra | `Optimize.cpp`, `LaplaceINLA.cpp`, `ARDGridSearch.cpp`, `BayesianModelAveraging.cpp`, `IterGP.cpp` | `SelfAdjointEigenSolver` | bypass |
| Iterative | `linop/Krylov.*` (Lanczos variance cache, stochastic Lanczos quadrature), `quantum/SpectralDeterminant.h` | matvec plus a small `SelfAdjointEigenSolver` on the tridiagonal | linop; host |
| 3N x 3N, k x k, 3 x 3 | IRC, dimer, NEB, `AtomicDimer.cpp` (`RayleighRitz.h`), curvature spectra, Kabsch | `SelfAdjointEigenSolver`, `JacobiSVD`, `GeneralizedSelfAdjointEigenSolver` (one site) | bypass; host by design |

There is no nonsymmetric `Eigen::EigenSolver` in `gpr/`. `TwoStageEigen` is
used by tests only; `ArrowheadEigen` is not on the append hot path.

Backend layer, per implementation: Eigen, CHOLMOD, stdpar, Kokkos and cuSOLVER
each define the full operation set; ScaLAPACK defines it plus the
`DistributedState` overloads (`cholesky_distributed`, `*_distributed` solves,
`forward_solve_mat_bilinear_distributed`, `cholesky_inverse_diagonal_distributed`,
`trace_*_distributed`, `cache_cholesky_inverse`, `factor_inverse_lower`,
`distributed_gemm_nn`, `distributed_symmetric_eigen`, the three thin SVDs);
SLATE adds `potrf_lower`, `potri_lower`, `trsm_left_lower`, `heev_lower`,
`rank_block_cholesky_append_lower` and `gram_lower` behind the same states.

Routing at the GP core: `trainingSolver()`, `backend().cholesky`, the solves,
`trace_*` and the log determinant reach the selected backend. These do not:
`Eigen::LLT` and `triangularView().solve` in the local energy path, the Laplace
slice, the serial append Schur complement and the PCG preconditioner; raw
`pdpotrf`, `pdtrsm`, `pdsyrk`, the canonical tile Cholesky and the SLATE
append; the Gram assembly; `trainingProduct`, CUTLASS and Scheme II products;
and the HS-SVD spectral predict and variance paths.

## 3. Backend concept

Three layers, one seam each (`gpr/linalg/BackendInterface.h`).

1. **Local dense backend.** One process, one execution space, one memory
   space. `BackendTraits<Tag>` gives `matrix_type`, `vector_type`,
   `execution` (`ExecutionKind`), `memory` (`MemoryKind`), `arithmetic`
   (`ArithmeticClass`), `resident`, `retains_factor` and `distributed`.
   `resident` means the operation set reads and writes operands in `memory`
   without staging; `retains_factor` means the backend keeps the physical
   factor in `memory` between solves, in `KokkosWorkspace` or `KokkosFactor`
   (Kokkos: true, resident: false, because the operation set still takes host
   operands). `Backend.h` checks that
   the selected backend satisfies `LocalDenseBackend`, the operation set on
   the traits' operand types, with a `static_assert`.
2. **Distributed layout and collectives.** `DistributedState` over MPI and
   BLACS: grid, descriptors, scatter and gather, cached factor, and the
   ordered, exact and disjoint reductions. One implementation. A local backend
   answers trivially: one rank, a 1 x 1 grid, reductions that return their
   input.
3. **Distributed kernel provider.** `DistributedKernelProvider` (abstract):
   `potrf_lower`, `potri_lower`, `trsm_left_lower`, `heev_lower`,
   `rank_block_cholesky_append_lower`, `gram_lower`, on `TileView` operands
   that carry the buffer, the descriptor and the `MemoryKind`. ScaLAPACK,
   SLATE (host or devices) and the canonical tile kernels implement it. The
   choice is made at run time by the existing `DistributedFactorization`
   selection, extended with the provider.

Contracts shared by all providers: every rank issues the same provider call
sequence (no cache-hit shortcut on one rank), a declared `ArithmeticClass`
(`SerialEqual` implies `GridInvariant`; `satisfies()` decides whether a
comparison applies), a `ThreadBudget` handed to the provider (nested BLAS
team counted inside it), `KernelWall` scopes kept so the "GP kernel times"
line is backend independent, and tile width and grid derived from N and the
rank count (the canonical kernels fix their tile order, so they do not vary
the tile with N).

Spaces. `MemoryKind` is `Host`, `CudaDevice`, `HipDevice`, `SyclDevice`;
`ExecutionKind` is `Serial`, `HostThreads`, `Cuda`, `Hip`, `Sycl`. Kokkos
reports the pair of its default execution space; the two members are defined
in `KokkosBackend.cpp`, the only place that may include the Kokkos headers. Eigen reports
`Serial`/`Host`, `SerialEqual`.

Operation set. Required of every local backend (checked): the ten functions
of section 1. `BackendContext::solve_covariance(_mat)` is a context member,
not part of the checked set: a backend that can fuse the two solves does it
inside its workspace and the rest compose the free functions. Further
members (syrk/Gram, small `eigh`, thin SVD, kernel-block assembly) are added
as backends implement them; callers ask `BackendTraits` before using one.

## 4. Kernel assembly as device kernels

Precedent in tree: `EnvironmentKernelWork.h` flat work items
(`EnvironmentPairJets`, `EnvironmentWeightedJacobians`,
`EnvironmentBlockEntries`) read flat arrays, write one entry per task, and sum
in a fixed order, so scheduling cannot change a bit. The stdpar GPU executor
runs them. The Kokkos path (`covariance_functions/EnvironmentKokkosAssembly.h`, kernels
in `EnvironmentKokkosAssembly.cpp`) runs the same functors with
`Kokkos::parallel_for` over environment data in execution memory, adds a
one-task-per-entry Gram step (ascending feature sum; the stdpar path uses
strided-batched GEMM), and downloads the blocks once as a host vector,
because the Kokkos backend's operands are host matrices. The functors carry `GPR_ENVIRONMENT_FUNCTION`, a host and
device qualifier when a CUDA or HIP compiler builds them and empty otherwise,
so host translation units never include Kokkos.

Pattern for the other kernels, in order of cost/benefit: (1) stationary
`SexpatCF` blocks from precomputed distances (flat arrays, `exp`, sums over
dimensions): same work-item shape; (2) Matern52 and the additive pair kernel;
(3) derivative blocks dK/dtheta as extra channels of the same batch. Results
are written into the covariance view in factor order. Handing that view to
the factorization without the host copy needs a device-resident matrix type
that the backend interface does not yet name (section 6).

## 5. What stays on the host

* The rgmin hyperparameter optimiser, line search, acquisition and every
  accept/reject decision, MPI, I/O, the potential oracle, and the jitter retry
  loop (they read only a bool, a scalar or a short vector).
* `CovarianceEquilibration::compute` (an O(n) scan of the diagonal, then the
  power-of-two scales are applied where the matrix lives).
* Species lookup, hash maps, virtual dispatch and per-class state of the
  covariance functions; assembly is staged into flat batches on the host and
  runs on the device.
* Small dense solves (k x k, 3N x 3N, Rayleigh-Ritz, arrowhead): too small to
  amortise a launch, and the spectral post-processing branches on the result.
* HS-SVD and the large symmetric eigensolvers until a backend implements
  `eigh` and thin SVD; they keep their own dispatch (dsyevr, dsbevd,
  cuSOLVER eigh).
* Anything that must equal the serial Eigen bits (`SerialEqual`), by
  declaration.

## 6. Residency

What exists, all Kokkos and all upstream of this series:

* Retained factor. The Kokkos `BackendContext` owns a `KokkosWorkspace` that
  holds the physical factor and the reusable device buffers. A solve against
  the factor the workspace already holds uploads only the right-hand side and
  downloads only the result; a different or mutated factor is uploaded again,
  decided by an exact comparison with the host witness. Independent contexts
  do not share a factor, and the buffers are released before
  `Kokkos::finalize`.
* Immutable factor. `KokkosFactor` copies one factor into owned storage; the
  source can change or vanish, queries upload their right-hand sides and
  return only results, and posterior queries reuse the owned factor instead of
  re-binding a host one.
* Device-owned posteriors. `KokkosDensePosterior` conditions a dense posterior
  with the covariance, equilibrated factor, coefficients and prediction
  intermediates in execution memory. `KokkosMolecularPosterior` does the same
  for the inverse-distance molecular GP: coordinates, targets and noise enter
  through host input boundaries, predictions and scalar fit derivatives leave
  through output boundaries, and descriptors, joint covariances, factors,
  coefficients and objective weights stay in execution memory
  (`KokkosJointKernel.h` assembles and contracts them, `factorHandle()` hands
  the device factor to `KokkosFactor` consumers, borders extend it at fixed
  hyperparameters). `GaussianProcessRegression::canUseDevicePosterior()`
  routes to it when the covariance is the Gaussian inverse-distance kernel
  with a Gaussian likelihood, the NLML objective, no HS-SVD, no correction
  and no manifold or geodesic kernel; every other model takes the host path
  through the backend functions.

The sexpat Gaussian-likelihood path that `canUseDevicePosterior()` accepts
keeps the factor, the coefficients and the joint kernel in execution memory
for fit, predict, predictive variance, leave-one-out calibration, the NLML
and its gradient, a hyperparameter step, an append, a directional curvature
and a mean Hessian action. Each of those enters as one packed upload
(`KokkosTransferBudget.h`, kinds 1–7) and leaves as the scalars or vectors
the caller asked for. On a host-memory backend the same boundary crossings
are mirror copies and are counted the same way. `getL()` and `getAlpha()`
remain explicit downloads of the object the caller named. A Kokkos build
leaves HS-SVD off unless the caller opts in, so the GP-NEB, dimer and
minimizer loops take this path. `KokkosResidentOperationTest` pins the
crossing counts.

Observation channel ids are owned by the posterior. Aliasing them into the
upload pack dangles on the next condition, because that condition replaces
the pack while an unchanged geometry skips the rebuild. A scalar length is
broadcast to one entry per pair type before it is compared or stored.
`canAppend` takes the enlarged observation-row count, not the geometry
count: channel rows do not collapse, so the inverse-distance table has one
row per observation. Host triangular solves call `KokkosBlas::trsm` on the
views' own execution space. The host derivative contraction sums each row
in column order and then adds the rows from first to last, so the gradient
bits do not depend on the OpenMP thread count. On a host-memory
backend the leave-one-out report is a serial factorization of the
resident covariance, read in place, so its scores are the same at every
thread count. `prediction_factors` falls
back to one kernel row and the posterior weights when HS-SVD is off; that
weight vector is an explicit download. The 300-degree-of-freedom tile
comparison opts into HS-SVD: it measures two host assemblies, and the
resident dense contraction of a 3010×3010 kernel is a different algorithm.

What stays on the host, with the size that crosses:

* The free-function and `BackendContext` route. `cholesky` of an n×n matrix
  downloads the factor, n² doubles. Callers that already hold a device factor
  (`KokkosFactor` built from a device view) upload only the right-hand side.
* A model outside `canUseDevicePosterior()`: HS-SVD when it is turned on,
  an atomic-environment model, a correction, a manifold or geodesic kernel,
  or an objective other than the NLML. The species-environment assembly
  returns a host vector, one download of `pairs * block_size` doubles per
  chunk, because that is the value the API returns. A pair whose scratch
  exceeds the budget throws; the chunk size is not raised to one.
* The rgmin line search. It reads a scalar and a short gradient, which are
  requested outputs of the device objective.
* HIP. This machine has `libhsa-runtime64` 5.7.1 and `libamd-comgr` 6.0 and
  no `hipcc`, so a HIP Kokkos is not buildable here. CUDA Kokkos 4.7.1 and
  Kokkos Kernels (Serial + CUDA, `sm_70`, CUBLAS) compile with `nvcc` 12.0
  and `g++-12`; there is no GPU here, so that build is not executed.
  `nvcc` 12.0 rejects the default GCC 13.

The device posteriors cover the inverse-distance Gaussian model. The
backend interface does not yet name their device matrix type in
`BackendTraits`. Callers that pass a host `L` keep working.

The distributed cached factor (`DistributedState::cache_L`, a host
`std::vector<double>`) is the same object at layer 2: when a provider reports
`resident`, the layout owns device tiles and `TileView::memory` says where
they are. Kokkos on ROCm and SLATE on ROCm can then share a device
allocation.

## 7. Validation of a non-default backend

Bitwise equality is a property only of `SerialEqual` backends. The Kokkos
backend is `Unconstrained`; it should be validated against the default
arithmetic to rounding-error bounds, not constants. The bounds, with
`gamma_k = k u / (1 - k u)` and `u = eps/2`:

* Cholesky: `|C - L L^T| <= gamma_{n+1} |L||L^T|` entrywise
  (Higham, thm 10.3).
* Triangular solve: `|L x - b| <= gamma_n |L||x|`.
* SPD solve against Eigen: `||x - x_ref|| <= 2 gamma_{3n+1} kappa_2(C) ||x_ref||`.
* Inverse: the same with `gamma_{4n}` and `||C^-1||`.
* Sums and dot products: `gamma_{k-1} sum |term|`.

The tests in tree (`KokkosBackendTest.cpp`, `KokkosResidentTest.cpp`, the two
lifetime probes, `KokkosPosteriorTest`, `KokkosJointKernelTest`,
`KokkosMolecularPosteriorTest` and `KokkosResidentOperationTest`) pin the
workspace and posterior contracts. The constant kernel is a rank-one update
of the factored sexpat block, the same rotation the host applies after
Cholesky. The operation test compares the posterior coefficients with that
Eigen factor. On the 14-row fixture `gamma_n kappa ||x||` is about 120 times
the rounding noise `n eps ||x||`, and `2 gamma_{3n+1} kappa ||x||` is wider.
The assertion uses `2 n eps ||x||`. Directional curvature is compared with
Eigen's objective; the allowance is twice the gap between two finite-difference
steps and is required to be smaller than the `(0,1)`, `(1,1)` and `(1,2)`
information entries. The same test pins every boundary crossing of fit,
predict, variance, leave-one-out, a hyperparameter step, append, curvature,
a Hessian action and the GP calls inside a short LJ minimizer, GP-NEB and
dimer. The other small fixtures use a fixed `1e-12`. Environment blocks are
bitwise equal to the host work items. One pair that does not fit in the
256 MiB scratch budget is an error. `KokkosBuildConfig.h` is installed
beside `KokkosBackend.h` and defines `GPR_KOKKOS_EXECUTION_KIND` and
`GPR_KOKKOS_MEMORY_KIND` for out-of-tree consumers.

Kokkos device spaces: CUDA/HIP are compile-checked only on machines without
the hardware; Serial and OpenMP run the tests. The resident posterior's
gradient, mean and variance are bit-identical across OpenMP thread counts
1, 2, 4 and 8. On a host Kokkos build the adatom GP-OIE band makes 13
oracle calls and OCINEB makes 14; the barrier is the same as the reference.

## 8. Coordination

* SLATE (bc-7b3e5760, PR 237, `docs/orgmode/development/design/slate_backend.org`):
  layers 2 and 3 above are its requirements. The provider interface and the
  traits are in `BackendInterface.h`; the SLATE work implements
  `DistributedKernelProvider` and moves the 200 `GPR_LINALG_SCALAPACK` blocks
  behind `BackendContext` members.
* Per-evaluation overhead (bc-40bf4850): the serial append (section 2.2) is
  the call a backend `cholesky_extend` would mirror; keep its change in
  `try_serial_append` and expose it as a backend operation after it lands.
* ABI 1.13 (bc-5d9fab68): nothing here touches the C ABI. The backend name
  string reported by `gpr_backend_name()` is unchanged.
