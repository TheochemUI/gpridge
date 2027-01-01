@0xcb672719fc31b8e4;

# Emit into gpr::schema so the unified-schema symbols (InputParameters,
# AcquisitionType, ...) do not collide with the legacy global-namespace
# gprd_params.capnp root that the dimer loader still consumes.
using Cxx = import "/capnp/c++.capnp";
using Rgpot = import "/rgpot/rpc/Potentials.capnp";
$Cxx.namespace("gpr::schema");

# =====================================================================
# Unified InputParameters schema for the whole gpridge project.
#
# This file replaces three previously independent configuration
# mechanisms:
#
#   1. schema/gprd_params.capnp -- the dimer-only capnp parameter set
#      consumed by the gprd driver (main.cpp).
#   2. The ~110 manual `strcmp` CLI flags parsed in main_neb.cpp's
#      parseCli() for the gprn NEB driver.
#   3. The scattered getenv("GPR_*") environment toggles formerly used for
#      model selection (GPR_LS_PRIOR, GPR_PC, GPR_BLOCK_LOO,
#      GPR_TRACE_LS, ...).
#
# New user-facing configuration options belong in this schema as
# discoverable, documented fields rather than new env vars or bare CLI
# strcmp flags. Diagnostic, debug, and kernel-path GPR_* environment
# switches remain in the library and are listed in
# docs/configuration.md and docs/orgmode/development/design/params_capnp.org.
# See docs/orgmode/development/design/params_capnp.org for the rationale,
# the migration table, and the extension recipe.
#
# Layout: small reusable enums and building-block structs first, then
# the modular GP / hyperparameter / uncertainty / trace sub-structs,
# then the method-selection union (dimer | neb), then the top-level
# InputParameters with the shared run setup.
#
# Doc-comments map every field to its old flag or env name so the C++
# consumer migration (a separate phase) is mechanical.
#
# Evolution: a field keeps its ordinal and type for good. A new field
# takes the next ordinal of its struct and a default that reproduces the
# behaviour without it, and currentSchemaVersion rises by one. A field
# is never renumbered, retyped or removed; a field that loses its meaning
# stays and is documented as ignored. Readers refuse a message whose
# schemaVersion is newer than currentSchemaVersion.
# scripts/check_capnp_evolution.py checks every struct and enum against
# schema/params.capnp.ordinals.
#
# Versions: 1, the schema before schemaVersion; 2, LinearAlgebra.mode,
# threads and trainingProductLibrary; 3, InputParameters.potentialConfig;
# 4, InputParameters.oraclePlugin. A version 4 message that omits gpr.prior
# still reads as zeros, as does every earlier version and a legacy
# gprd_params message.
# 5, NebParams.vibrationalStencil and DimerParams.vibrationalStencil, and
# the canonical dimer defaults prior_nu=20 and prior_s2=1.
# A message whose schemaVersion is at least 5 that omits gpr.prior reads
# as those defaults. Nothing converts an older omitted prior, and GP
# initialization rejects a non-positive nu or s2 by name.
# 6, Uncertainty.stablePosteriorVariance and GprModel.useRigidNullDeflation.
# 7, InputParameters.gpInit.
# 8, DimerParams.useSellaInternal and VibrationalStencil.lanczos.
# =====================================================================

const currentSchemaVersion :UInt16 = 8;

# ---------------------------------------------------------------------
# Reusable enums (shared across dimer + NEB + GP)
# ---------------------------------------------------------------------

# Optimizer for the dimer rotation/translation phases.
# Mirrors gprd_params.capnp::DimerOptimizer.
enum DimerOptimizer {
  lbfgs @0;
}

# Hyperparameter optimizer algorithm. Mirrors
# gprd_params.capnp::HyperparameterOptimizer; the C++ side resolves
# this together with `HyperparameterOptimization.mode` (see
# gpr::HyperparameterOptimizationMode { SCG, INLA, MAP_LBFGS }).
enum HyperparameterOptimizer {
  scg @0;    # SCG_opt (params.optimization_alg = "SCG_opt")
  adam @1;   # Adam optimizer
}

# Objective used when fitting hyperparameters.
# - nlml:    negative log marginal likelihood (the default).
# - loo:     leave-one-out CV negative log predictive density
#            (--hyperparameter-objective loo; gpr::HyperparameterObjectiveMode::LOO).
# - blockLoo: schema name for gpr::HyperparameterObjectiveMode::LOCAL_LOO
#            (CLI --hyperparameter-objective local-loo). Each held-out
#            geometry is conditioned on its own kernel-metric
#            neighborhood. Selected by the objective field, not by an
#            environment variable. Requires >=8 geometry blocks to
#            calibrate. See gpr/ml/gp/EnergyGradient.cpp.
enum HyperparameterObjective {
  nlml @0;
  loo @1;
  blockLoo @2;
}

# SCG curvature evaluation. Mirrors gprd_params.capnp::ScgCurvatureMode.
enum ScgCurvatureMode {
  exact @0;
  finiteDifference @1;
  nlmlHessianVector @2;
}

# Distance metric for trust / early-stopping. Mirrors
# gprd_params.capnp::DistanceMetric and gpr::DistanceMetricType.
# Trust default is `emd` (--trust-metric emd).
enum DistanceMetric {
  max1DLog @0;
  rmsd @1;
  emd @2;
}

# Force-norm used to declare convergence. Mirrors
# gprd_params.capnp::ConvergenceForceNorm.
enum ConvergenceForceNorm {
  l2Norm @0;
  linfNorm @1;
  maxForceOnAtom @2;
}

# Posterior uncertainty estimator. Maps to gpr::UncertaintyMode
# (structures/Structures.h: MAP, BMA, LAPLACE, EB, SVGD, LAPLACE_SLICE).
# Selected via --uncertainty-mode {map|laplace|laplace-slice|eb|svgd|bma}.
enum UncertaintyMode {
  map @0;          # --uncertainty-mode map (default)
  laplace @1;      # --uncertainty-mode laplace
  laplaceSlice @2; # --uncertainty-mode laplace-slice
  bma @3;          # --uncertainty-mode bma
  svgd @4;         # --uncertainty-mode svgd
  eb @5;           # --uncertainty-mode eb
}

# Hyperparameter workflow selected by --hyperparameter-mode.
enum HyperparameterWorkflowMode {
  mapLbfgs @0;
  scg @1;
  inla @2;
}

# Rotational averaging policy selected by --metatomic-so3-policy.
enum MetatomicSo3Policy {
  raw @0;
  adaptive @1;
  always @2;
}

# NEB driver mode. Maps to gpr::neb::NEBMode via --nebmode.
enum NebMode {
  standard @0;  # --nebmode standard (all images evaluated, no GP)
  aie @1;       # --nebmode aie (all images evaluated, GP inner relax)
  oie @2;       # --nebmode oie (one image evaluated per iter)
  gpAie @3;     # --nebmode gp_aie (compat spelling of GP-OIE)
  gpOie @4;     # --nebmode gp_oie (default; GP inner relax + 1 oracle eval)
}

# Saddle step of the IRC certificate. measured builds the Cartesian
# central-difference Hessian. model uses the fitted mean Hessian when
# that stencil was not stored.
enum IrcSaddleHessian {
  measured @0;  # --irc-saddle-hessian measured
  model @1;     # --irc-saddle-hessian model
}

# Coordinates a true-oracle Hessian stencil displaces, or the solver that
# certifies the saddle index.
# full measures every Cartesian coordinate. vibrational measures only
# the vibrational directions and can call a borderline mode resolved
# where full calls it unresolved. lanczos certifies the lowest curvatures
# with rgsaddle's block-Lanczos solver.
enum VibrationalStencil {
  full @0;          # --vibrational-stencil full
  vibrational @1;   # --vibrational-stencil vibrational
  lanczos @2;       # --vibrational-stencil lanczos
}

# Acquisition strategy for image selection. Maps to
# gpr::neb::AcquisitionType via --acquisition.
enum AcquisitionType {
  maxVariance @0;        # --acquisition max_variance
  maxForce @1;
  ucb @2;                # --acquisition ucb
  thompsonSampling @3;   # --acquisition thompson
  imspe @4;              # --acquisition imspe
  expectedImprovement @5; # --acquisition ei
  priorityCascade @6;    # --acquisition priorityCascade
  tpe @7;                # --acquisition tpe (default)
  psbax @8;              # --acquisition psbax (Bayesian algorithm execution)
}

# Variance-arm representation: which Laplace posterior approximation /
# sampler feeds the predictive variance. Captures the
# --use-psis-laplace / --use-psis-deterministic / --use-delta-method
# triplet as one discoverable choice instead of three booleans whose
# legal combinations are implicit.
# - psisDeterministic: PSIS-Laplace with deterministic IS draws
#                      (--use-psis-deterministic, the gprn default).
# - psisRandom:        PSIS-Laplace with random IS draws
#                      (--use-psis-laplace).
# - deltaMethod:       INLA-Delta variance (--use-delta-method).
# - none:              plain Laplace / slice variance (no PSIS, no delta).
enum VarianceArm {
  psisDeterministic @0;
  psisRandom @1;
  deltaMethod @2;
  none @3;
}

# ---------------------------------------------------------------------
# Reusable building-block structs (carried over from gprd_params.capnp)
# ---------------------------------------------------------------------

# A generic block for defining convergence criteria.
struct ConvergenceCriteria {
  force @0 :Float64;
  angle @1 :Float64;  # Used for rotations
}

# A generic block for iteration settings.
struct IterationControl {
  maxIterations @0 :UInt64;
  useGpr @1 :Bool = true;
}

# Dimer translation step controls.
struct TranslationParams {
  stepLength @0 :Float64;
  maxStepLength @1 :Float64;
  rotremThresh @2 :Float64;
}

# Control parameters for the initial rotation phase (dimer).
struct InitialRotationControl {
  maxIterations @0 :UInt64;        # Maps to num_iter_initrot
  useGpr @1 :Bool = true;          # Maps to initrot_nogp (inverted)
  convergenceAngle @2 :Float64;    # Maps to T_anglerot_init
}

# Control parameters for the main dimer relaxation loop.
struct RelaxationControl {
  maxOuterIterations @0 :UInt64;          # Maps to num_bigiter
  maxInnerIterations @1 :UInt64;          # Maps to num_iter
  maxRotationIterations @2 :UInt64;       # Maps to num_iter_rot_gp
  convergence @3 :ConvergenceCriteria;    # T_anglerot_gp + GP-surface force
  assumeManyIterations @4 :Bool;          # Maps to islarge_num_iter
  useGprForInitialTranslation @5 :Bool = true;  # Maps to inittrans_nogp (inverted)
  warmupFromInitialLocation @6 :UInt64;   # Maps to num_bigiter_initloc
  warmupFromInitHyperparameters @7 :UInt64; # Maps to num_bigiter_initparam
}

# ---------------------------------------------------------------------
# Shared GP model + hyperparameter optimization + linear algebra
# ---------------------------------------------------------------------

# Parameters for the GPR model itself. Shared by the dimer and the NEB
# GP-OIE branch (main_neb.cpp::makeGpSetup applies these as the
# canonical GP defaults). Carried over from gprd_params.capnp::GprModel.
struct GprModel {
  gpSigma2 @0 :Float64;                 # params.gp_sigma2 (default 1e-4)
  jitterSigma2 @1 :Float64;             # params.jitter_sigma2 (relative nugget, default 1e-4)
  noiseSigma2 @2 :Float64;              # params.sigma2 (default 1e-4)
  useAlphaKPredictMean @4 :Bool = true;
  useAlphaKLaplaceMean @5 :Bool = true;
  skipScgThreshold @6 :Float64 = 0.0;   # GPR_SKIP_SCG_THRESHOLD analogue; theta-shift skip gate
  useTrainingGeometryHandle @7 :Bool = true;
  profilePredictMean @8 :Bool = false;  # --profile-predict-mean
  profileEnergySplit @9 :Bool = false;  # --profile-energy-split
  profileGradientSplit @10 :Bool = false; # --profile-gradient-split
  logTrainingGeometry @11 :Bool = false;
  logRankBlockCholesky @12 :Bool = false; # Deprecated compatibility field; ignored with a warning.
  useZblPriorMean @13 :Bool = false;    # --gp-zbl-prior-mean
  disableOutputNormalization @14 :Bool = false;  # --gp-no-output-norm
  useRigidNullDeflation @15 :Bool = false;  # --gp-rigid-null-deflation

  # Published Student-t prior (params.prior_mu/nu/s2; defaults mu=0, nu=20,
  # s2=1). Default lives on the struct pointer rather than on Prior.nu/s2 so
  # existing binary messages serialized with zero primitive defaults are not
  # XOR-corrupted. Readers apply this default only when schemaVersion is at
  # least 5. An absent pointer on an older message,
  # including version 4, stays zeros.
  struct Prior {
    mu @0 :Float64;
    nu @1 :Float64;
    s2 @2 :Float64;
  }
  prior @3 :Prior = (mu = 0.0, nu = 20.0, s2 = 1.0);
}

# HS-SVD stable-basis solver options. Maps to the --gp-hssvd* CLI
# family in main_neb.cpp. The dual-route eigendecomposition is the
# production-record configuration.
struct HsSvd {
  useSolver @0 :Bool = true;                 # --gp-hssvd
  useObjectiveContractions @1 :Bool = true;  # --gp-hssvd-objective-contractions
  dualChopTol @2 :Float64 = 1e-6;            # --gp-hssvd-dual-chop-tol (spectrum-rank truncation)
  dualRandomizedSketch @3 :Int32 = 0;        # --gp-hssvd-dual-randomized-sketch
  dualLapackRrr @4 :Bool = true;             # --gp-hssvd-dual-lapack-rrr (dual N_obs x N_obs route)
  localActiveSetSize @5 :Int32 = 0;          # --gp-hssvd-local-active-set-size
  localPosteriorActiveSetSize @6 :Int32 = 0; # --gp-hssvd-local-posterior-active-set-size
  # Marchildon-Zingg principled diagonal nugget (arXiv:2307.05855): bound
  # cond(K_tilde + eta I) <= kappaMax with a data-driven nugget, folded onto
  # the kernel before factorization (dense AND dual HS-SVD paths). Was env
  # GPR_PRINCIPLED_NUGGET / GPR_KAPPA_MAX.
  principledNugget @7 :Bool = true;          # --principled-nugget
  kappaMax @8 :Float64 = 0.0;                # --kappa-max (0 / <=1 = principledKappaMaxDefault())
}

# Distributed / accelerated linear-algebra backends. Carried over from
# gprd_params.capnp::LinearAlgebra; the NEB --scalapack-* flags feed
# the same fields.
struct LinearAlgebra {
  scalapackBlockSize @0 :Int32 = 0;     # --scalapack-block-size
  scalapackNprow @1 :Int32 = 0;         # --scalapack-nprow
  cutlassPluginPath @2 :Text = "";      # CUTLASS GEMM plugin .so path
  # Schema version 2:
  mode @3 :LinalgMode = reproducible;   # reserved, must be zero
  threads @4 :Int32 = 0;                # --linalg-threads; 0 keeps the default
  trainingProductLibrary @5 :Text = ""; # --training-product-library
}

# Reserved wire values. The reader rejects any nonzero value.
enum LinalgMode {
  reproducible @0;
  library @1;
}

# Length-scale prior selection. The GP uses ls-prior if set, else PC if
# set, else neither.
# - lengthScalePrior: two-sided chemistry-centered log-Gaussian
#                     hierarchical prior on the per-pairtype length
#                     scales (--ls-prior; default on;
#                     setHierarchicalPrior in GaussianProcessRegression.cpp).
# - pcPrior:          one-sided penalized-complexity (PC) exponential
#                     prior on the length scales (off; the Karvonen
#                     --ls-prior is the production default;
#                     setPcLengthScalePrior).
struct LengthScalePriors {
  lengthScalePrior @0 :Bool = true;   # --ls-prior
  pcPrior @1 :Bool = false;
}

# Settings for optimizing the GPR hyperparameters. Carried over from
# gprd_params.capnp::HyperparameterOptimization, extended with the
# `objective` field (replaces the env GPR_BLOCK_LOO + the
# --hyperparameter-objective flag) and a length-scale prior block
# (replaces env GPR_LS_PRIOR / GPR_PC).
struct HyperparameterOptimization {
  algorithm @0 :HyperparameterOptimizer;        # scg | adam
  checkDerivative @1 :Bool;                      # params.check_derivative
  maxIter @2 :Int32;                             # params.max_iter
  tolFunc @3 :Float64;                           # params.tolerance_func
  tolSol @4 :Float64;                            # params.tolerance_sol
  objective @7 :HyperparameterObjective = nlml;  # --hyperparameter-objective; blockLoo was env GPR_BLOCK_LOO
  lengthScalePriors @8 :LengthScalePriors;       # was env GPR_LS_PRIOR / GPR_PC
  workflowMode @9 :HyperparameterWorkflowMode = inla; # --hyperparameter-mode
  # Explicit selections can equal the schema default; absent selections let
  # the driver choose the optimizer and objective associated with its profile.
  workflowModeExplicit @10 :Bool = false;
  objectiveExplicit @11 :Bool = false;

  struct ScgOptions {
    lambdaLimit @0 :Float64;                     # params.lambda_limit
    lambda @1 :Float64;                          # params.lambda
    curvatureMode @2 :ScgCurvatureMode = exact;  # params.curvature_mode
  }
  struct AdamOptions {
    lr @0 :Float64;
    lrd @1 :Float64;
    b1 @2 :Float64;
    b2 @3 :Float64;
    eps @4 :Float64;
    weightDecay @5 :Float64;
    amsgrad @6 :Bool;
  }

  union {
    scg @5 :ScgOptions;
    adam @6 :AdamOptions;
  }
}

# Uncertainty / variance-arm configuration. Replaces the
# --uncertainty-mode + --use-psis-* + --use-delta-method + accept-tau
# + inner-unc CLI cluster with one discoverable block.
struct Uncertainty {
  mode @0 :UncertaintyMode = map;          # --uncertainty-mode
  varianceArm @1 :VarianceArm = psisDeterministic; # --use-psis-laplace/-deterministic/--use-delta-method
  rffFeatures @2 :Int32 = 0;               # --rff-features (0 = exact GP, -1 = auto)
  # 0 derives the automatic force tolerance from the gradient noise.
  rffForceTolFraction @6 :Float64 = 0;     # --rff-force-tol-fraction
  # Posterior-variance acceptance gate for the dimer/CI burst.
  # acceptTau is absolute (--variance-accept-tau); acceptTauRelative is
  # the relative gate (--variance-accept-tau-relative; sentinel < 0 =
  # leave the controller default).
  acceptTau @3 :Float64 = 0.0;             # --variance-accept-tau
  acceptTauRelative @4 :Float64 = -1.0;    # --variance-accept-tau-relative
  # Relative per-image variance halt during inner relaxation
  # (--inner-unc-relative; 0 = off, the validated default).
  innerUncRelative @5 :Float64 = 0.0;      # --inner-unc-relative
  # Reserved since all predictions use the bordered pivot. Readers ignore
  # this field. Its ordinal stays assigned to the version 6 declaration.
  stablePosteriorVariance @7 :Bool = false;
}

# ---------------------------------------------------------------------
# Trace / output controls (replaces env GPR_TRACE_LS; adds the h5
# extension for con-v2 geometry storage)
# ---------------------------------------------------------------------

struct Trace {
  # Emit the final length scales / magnSigma2 / noise per fit to stderr.
  # Was env GPR_TRACE_LS (gpr/ml/gp/Optimize.cpp).
  hyperparameters @0 :Bool = false;
  # Store every sampled geometry as a readcon con-v2 frame with a JSON
  # header (energy/units/neb_band/neb_bead), the multi-frame path
  # writer in main_neb.cpp::writePathCon. Drives the h5 extension that
  # mirrors the band into a discoverable con file.
  geometriesConV2 @1 :Bool = false;
  # Record a per-outer-iteration band history (predicted band energies,
  # per-image posterior ENERGY variance, NEB force norms, and the live GP
  # hyperparameters) into the h5 /trace group and, when geometriesConV2 is
  # also set, into a per-(outer,image) con-v2 trace file. The variance trace
  # is the diagnosis surface for a band collapsing past an unsampled saddle:
  # a correct GP reports HIGH variance at the unsampled ridge. Maps to
  # --trace-band-history (+ --trace-con for the geometry frames). Off by
  # default; recording costs O(n_outer * n_images) doubles.
  bandHistory @2 :Bool = false;
  traceConPath @3 :Text;                 # --trace-con
}

# ---------------------------------------------------------------------
# Ancillary modules (carried over from gprd_params.capnp)
# ---------------------------------------------------------------------

struct Pruning {
  usePrune @0 :Bool;          # Deprecated compatibility field; true is ignored with a warning.
  pruneBegin @1 :Int32;
  pruneNVals @2 :Int32;
  pruneThreshold @3 :Float64;
}

struct Debug {
  reportLevel @0 :Int32;
  debugLevel @1 :Int32;
  debugOutDir @2 :Text;
  debugPosFile @3 :Text;
  debugEnergyFile @4 :Text;
  debugGradFile @5 :Text;
  debugOutExt @6 :Text;
  debugOffsetMidPoint @7 :Float64;
  debugDy @8 :Float64;
  debugDz @9 :Float64;
  profileDimerTimes @10 :Bool = false;
}

struct EarlyStopping {
  distMetric @0 :DistanceMetric;
  threshold @1 :Float64;
  useAdaptiveThreshold @2 :Bool = false;
  adaptiveA @3 :Float64 = 1.3;
  adaptiveFloor @4 :Float64 = 0.25;
  tMin @5 :Float64 = 0.15;
  deltaExplore @6 :Float64 = 0.35;
  halfLife @7 :Int32 = 50;
}

struct RunSelector {
  iDist @0 :Int32;
  iRun @1 :Int32;
  sepDists @2 :List(Float64);
}

# ---------------------------------------------------------------------
# Method-specific parameter sets (selected by the top-level union)
# ---------------------------------------------------------------------

# Dimer / min-mode saddle search. The fields here are the dimer-only
# block from gprd_params.capnp::InputParameters.problem plus its
# dimer-specific vectors (orient/displaced positions).
struct DimerParams {
  actdistFro @0 :Float64;
  dimerSep @1 :Float64;
  methodRot @2 :DimerOptimizer;
  methodTrans @3 :DimerOptimizer;
  paramTrans @4 :TranslationParams;

  # Final convergence force on the *true* PES (Maps to T_dimer).
  finalConvergenceForce @5 :Float64;
  initialRotations @6 :InitialRotationControl;
  relaxation @7 :RelaxationControl;

  # Other dimer algorithm parameters.
  divisorTdimerGP @8 :Int32;
  midpointMaxDisp @9 :Float64;          # Maps to disp_max
  ratioAtLimit @10 :Float64;
  convergenceForceNorm @11 :ConvergenceForceNorm = l2Norm;

  # Dimer-specific geometry vectors (moved from .dat files).
  orientInit @12 :List(Float64);
  orientStart @13 :List(Float64);
  displacedPositions @14 :List(Float64);

  # Oracle Hessian stencil. Default full reproduces the stencil that
  # measures every Cartesian coordinate.
  vibrationalStencil @15 :VibrationalStencil = full; # --vibrational-stencil

  # Surrogate saddle relaxation with rgsaddle automatic redundant-internal
  # Sella P-RFO and analytic GP Hessian-vector products.
  useSellaInternal @16 :Bool = false; # --use-sella-internal
}

# L-BFGS controls for the NEB inner relaxation. Maps to the
# --neb-lbfgs-* flags (main_neb.cpp). The sketch* fields drive the
# optional sketched L-BFGS (0 = standard L-BFGS).
struct NebLbfgs {
  maxMove @0 :Float64 = 0.1;             # --neb-lbfgs-max-move
  memory @1 :Int32 = 20;                 # --neb-lbfgs-memory
  inverseCurvature @2 :Float64 = 0.01;   # --neb-lbfgs-inverse-curvature
  finiteDifference @3 :Float64 = 1e-6;   # --neb-lbfgs-finite-difference
  autoScale @4 :Bool = true;             # --neb-lbfgs-auto-scale
  angleReset @5 :Bool = true;            # --neb-lbfgs-angle-reset
  distanceReset @6 :Bool = true;         # --neb-lbfgs-distance-reset
  sketchHistory @7 :Int32 = 0;           # --neb-lbfgs-sketch-history (0 = std L-BFGS)
  sketchSeed @8 :UInt64 = 1;             # --neb-lbfgs-sketch-seed
  sketchH0Rank @9 :Int32 = 0;            # --neb-lbfgs-sketch-h0-rank (0 = scalar H0)
  sketchH0Eps @10 :Float64 = 1e-3;       # --neb-lbfgs-sketch-h0-eps
  newtonAgreement @11 :Float64 = 2.0;    # --neb-lbfgs-newton-agreement
}

# Trust-region / certifier controls for the GP-OIE inner relaxation.
# Maps to the --trust-* flags + --use-adaptive-trust (main_neb.cpp).
# The fixed-EMD certificate (useAdaptive = false) is the validated
# production default.
struct NebTrust {
  metric @0 :DistanceMetric = emd;       # --trust-metric
  useAdaptive @1 :Bool = false;          # --use-adaptive-trust
  radius @2 :Float64 = 0.5;              # --trust-radius
  adaptiveA @3 :Float64 = 1.3;           # --trust-adaptive-A
  adaptiveFloor @4 :Float64 = 0.25;      # --trust-adaptive-floor
  tMin @5 :Float64 = 0.15;               # --trust-t-min
  deltaExplore @6 :Float64 = 0.35;       # --trust-delta-explore
  halfLife @7 :Int32 = 50;               # --trust-half-life
  ratioAtLimit @8 :Float64 = 0.4;        # --trust-ratio-at-limit
}

# OCINEB: interleaved NEB + min-mode-following (MMF) dimer bursts on the
# climbing image. Maps to the --use-mmf + --mmf-* + --rg-minmode-dimer
# flags (main_neb.cpp).
struct NebMmf {
  useMmf @0 :Bool = false;               # --use-mmf
  triggerForce @1 :Float64 = 0.0;        # --mmf-trigger-force (0 = off)
  triggerFactor @2 :Float64 = 0.31;      # --mmf-trigger-factor (lambda_rel)
  maxSteps @3 :Int64 = 0;                # --mmf-max-steps (0 = condition)
  ciStabilityCount @4 :Int64 = 5;        # --mmf-ci-stability-count
  angleTol @5 :Float64 = 0.85;           # --mmf-angle-tol
  maxPhases @6 :Int32 = 0;               # --mmf-max-phases (0 = condition)
  maxInnerIter @7 :Int32 = 0;            # --mmf-max-inner-iter (0 = condition-driven)
  maxRotIter @8 :Int32 = 10;             # --mmf-max-rot-iter
  evalImage1 @9 :Bool = true;            # --mmf-eval-image1
  perturb @10 :Float64 = 0.05;           # --mmf-perturb (A along mode)
  keepImproving @11 :Bool = true;        # --mmf-keep-improving
  imspeSoftThreshold @12 :Float64 = 0.0; # --mmf-imspe-soft-threshold
  rgMinmodeDimer @13 :Bool = false;    # --rg-minmode-dimer
}

# NEB chain driver parameters. Maps to the bulk of main_neb.cpp's
# CliArgs (the method-specific NEB knobs; the GP / uncertainty / linear
# algebra knobs live in the shared top-level blocks).
struct NebParams {
  nImages @0 :Int32 = 8;                 # --nimages
  mode @1 :NebMode = gpOie;              # --nebmode
  acquisition @2 :AcquisitionType = tpe; # --acquisition

  # Convergence / iteration budget.
  convergedForce @3 :Float64 = 0.05;     # --converged-force (eV/A)
  maxIterations @4 :Int32 = 200;         # --max-iterations (outer)
  maxInnerIter @5 :Int32 = 0;            # Nonpositive uses condition-driven GP relaxation.

  # Spring constants (eOn energy-weighted taper).
  springConstant @6 :Float64 = 5.0;      # --spring-constant (k_max)
  springConstantMin @7 :Float64 = -1.0;  # --spring-constant-min (<0 = 0.1*k_max)
  geometricSpring @8 :Bool = false;      # --geometric-spring

  # Climbing image.
  climbingImage @9 :Bool = true;         # --climbing-image
  climbingImageConvergedOnly @10 :Bool = true; # --climbing-image-converged-only
  ciActivationTol @11 :Float64 = 0.5;    # --ci-activation-tol (eOn ci_after)
  ciActivationFactor @12 :Float64 = 0.8; # --ci-activation-factor (eOn ci_after_rel)

  # Initial path construction.
  idpp @13 :Bool = false;                # --idpp
  sidpp @14 :Bool = true;                # --sidpp (sequential IDPP, eOn default)
  sidppAlpha @15 :Float64 = 0.33;        # --sidpp-alpha
  sidppGeodesic @16 :Bool = false;       # --sidpp-geodesic

  # Endpoint assignment / mid-run realignment (IRA).
  endpointAssign @17 :Bool = true;       # --endpoint-assign
  endpointAssignKmax @18 :Float64 = 1.8; # --endpoint-assign-kmax
  midrunRealign @19 :Bool = false;       # --midrun-realign

  # Reparametrization.
  reparamPeriod @20 :Int32 = 0;          # --neb-reparam-period
  reparamTol @21 :Float64 = -1.0;        # --neb-reparam-tol
  eonInnerMode @22 :Bool = false;        # --neb-eon-inner-mode

  # Acquisition / picker / per-image GP.
  threePhasePicker @23 :Bool = true;     # --three-phase-picker / --no-three-phase-picker
  seedFullChain @24 :Bool = false;       # --seed-full-chain
  oieEvals @25 :Int32 = 1;               # --oie-evals (evals per iter)
  perImageMinTrain @26 :Int32 = 3;       # --neb-per-image-min-train
  perImageKnn @27 :Int32 = 10;           # --neb-per-image-knn
  imspeRefitSkipRelativeTol @28 :Float64 = 0.0; # --imspe-refit-skip-relative-tol
  thetaShiftSkipTol @29 :Float64 = 0.0;  # --theta-shift-skip-tol
  thetaShiftSkipAuto @30 :Bool = false;  # --theta-shift-skip-auto
  gpWarmStartMaxIter @31 :Int32 = 3;     # Reserved for wire compatibility; ignored.

  # Scale-free trust region (TuRBO/LABCAT fraction-of-spread). The EMD trust
  # radius is anchored to scalefreeTau * median pairwise EMD spread of the
  # training set, so tau stays a dimensionless O(1) knob. Was env
  # GPR_SCALEFREE_TRUST / GPR_SCALEFREE_TAU.
  scalefreeTrust @35 :Bool = false;      # --scalefree-trust
  scalefreeTau @36 :Float64 = 0.5;       # --scalefree-tau
  geodesicImagePrior @37 :Bool = false;  # --gp-geodesic-image-prior

  # Sub-blocks.
  lbfgs @32 :NebLbfgs;                    # --neb-lbfgs-*
  trust @33 :NebTrust;                    # --trust-* / --use-adaptive-trust
  mmf @34 :NebMmf;                        # --use-mmf / --mmf-*
  forceNorm :union {
    automatic @38 :Void;
    selected @39 :ConvergenceForceNorm;
  }

  # Saddle step of the IRC certificate. Default measured.
  ircSaddleHessian @40 :IrcSaddleHessian = measured; # --irc-saddle-hessian

  # Oracle Hessian stencil. Default full.
  vibrationalStencil @41 :VibrationalStencil = full; # --vibrational-stencil
}

# Presence for optional GP initialization overrides. The value fields remain
# in GprModel and HyperparameterOptimization. This list distinguishes an
# explicit zero from omission without changing the defaults of binary files.
enum GpInitializationField {
  covarianceNoise @0;
  jitter @1;
  likelihoodNoise @2;
  maxIterations @3;
  functionTolerance @4;
  solutionTolerance @5;
}

# An rgpot engine plugin named by its library and the parameters message
# handed to rgpot_engine_create, so a backend needs no entry in the engine
# table. The field names follow the plugin arm of the rgconf
# PotentialConfig. paramsPath and opaquePayload are alternatives; the payload
# wins when both are set.
struct OraclePlugin {
  pluginName @0 :Text;      # label for reports; not used to find the library
  libraryPath @1 :Text;     # engine library, a path or a name for the search
  paramsPath @2 :Text;      # file whose bytes are passed to the engine
  opaquePayload @3 :Data;   # the same bytes carried in the message
}

# Metatomic oracle controls; model and device are shared top-level fields.
struct MetatomicConfig {
  rotations @0 :Int32 = 0;
  so3Probe @1 :Bool = false;
  so3Policy @2 :MetatomicSo3Policy = adaptive;
  uncertaintyThreshold @3 :Float64 = 1.0;
}

# ---------------------------------------------------------------------
# Top-level unified configuration
# ---------------------------------------------------------------------

struct InputParameters {
  # --- Shared run setup (applies to both methods) ---
  potential @0 :Text = "lj";             # --potential {lj|cuh2|xtb|gfn2|gfnff|metatomic}
  model @1 :Text;                        # --model (metatomic .pt path)
  reactant @2 :Text;                     # --reactant (NEB endpoint .con)
  product @3 :Text;                      # --product (NEB endpoint .con)
  configFile @4 :Text;                   # dimer atomic config .con (gprd_params.capnp::configFile)
  output @5 :Text = "gpr_neb_out.h5";    # --output (HDF5 path)
  conOutput @6 :Text;                    # --write-con (multi-frame con-v2 path)
  cellDimensions @7 :List(Float64);      # box vector (gprd_params.capnp::cellDimensions)
  seed @8 :UInt32 = 42;                  # --seed
  device @9 :Text = "cpu";               # --device {cpu|cuda}

  # --- Shared GP / hyperparameter / linear-algebra / uncertainty ---
  gpr @10 :GprModel;
  optimizer @11 :HyperparameterOptimization;
  hsSvd @12 :HsSvd;
  linearAlgebra @13 :LinearAlgebra;
  uncertainty @14 :Uncertainty;
  trace @15 :Trace;

  # --- Ancillary modules ---
  pruning @16 :Pruning;
  debug @17 :Debug;
  earlyStopping @18 :EarlyStopping;
  runSelector @19 :RunSelector;
  metatomic @22 :MetatomicConfig;
  gpInitializationFields @23 :List(GpInitializationField);

  # Revision of this schema the writer used; see currentSchemaVersion. A
  # message from before the field existed reads as 1.
  schemaVersion @24 :UInt16 = 1;

  # Oracle constructor settings use the canonical rgpot configuration.
  potentialConfig @25 :Rgpot.PotentialConfig;

  # Engine plugin for the oracle. Set, it selects the engine path whatever
  # the potential name.
  oraclePlugin @26 :OraclePlugin;

  # Trained GP file (--gp-init). Empty starts from no seed.
  gpInit @27 :Text;

  # --- Method selection: a run is either a dimer search or a NEB. ---
  method :union {
    dimer @20 :DimerParams;
    neb @21 :NebParams;
  }
}
