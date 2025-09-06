@0x9ffe5ee8b2bd5ed9;

# --- Reusable Enums for Type Safety ---

enum DimerOptimizer {
  lbfgs @0;
}

enum HyperparameterOptimizer {
  scg @0;
  adam @1;
}

# --- Reusable Building Block Structs ---

# A generic block for defining convergence criteria.
struct ConvergenceCriteria {
  force @0 :Float64;
  angle @1 :Float64; # Used for rotations
}

# A generic block for iteration settings.
struct IterationControl {
  maxIterations @0 :UInt64;
  useGpr @1 :Bool = true; # Default to using GPR unless specified otherwise
}

struct TranslationParams {
  stepLength @0 :Float64;
  maxStepLength @1 :Float64;
  rotremThresh @2 :Float64;
}

# Parameters for the GPR model itself.
struct GprModel {
  gpSigma2 @0 :Float64;
  jitterSigma2 @1 :Float64;
  noiseSigma2 @2 :Float64; # from p.sigma2

  struct Prior {
    mu @0 :Float64;
    nu @1 :Float64;
    s2 @2 :Float64;
  }
  prior @3 :Prior;
}

# Settings for optimizing the GPR hyperparameters.
struct HyperparameterOptimization {
  algorithm @0 :HyperparameterOptimizer;
  checkDerivative @1 :Bool;
  maxIter @2 :Int32;
  tolFunc @3 :Float64;
  tolSol @4 :Float64;

  struct ScgOptions {
    lambdaLimit @0 :Float64;
    lambda @1 :Float64;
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

# --- Top-Level Configuration Struct ---

struct InputParameters {
  # --- Problem Setup and Dimer Control ---
  # These parameters define the core physics and setup of the GPR-Dimer problem.
  problem :group {
    actdistFro @0 :Float64;
    dimerSep @1 :Float64;
    methodRot @2 :DimerOptimizer;
    methodTrans @3 :DimerOptimizer;

    paramTrans @4 :TranslationParams;

    # Convergence and iteration control
    finalConvergence @5 :ConvergenceCriteria;
    initialRotations @6 :IterationControl;
    relaxationRotations @7 :IterationControl;

    divisorTdimerGP @8 :Int32;
    midpointMaxDisp @9 :Float64;
    ratioAtLimit @10 :Float64;
    maxOuterIterations @11 :Int32;
  }

  # --- GPR Model & Optimization ---
  gpr @12 :GprModel;
  optimizer @13 :HyperparameterOptimization;

  # --- Ancillary Modules ---
  struct Pruning {
    usePrune @0 :Bool;
    pruneBegin @1 :Int32;
    pruneNVals @2 :Int32;
    pruneThreshold @3 :Float64;
  }
  pruning @14 :Pruning;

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
  }
  debug @15 :Debug;

  # --- Run-Specific Setup (Not part of the core algorithm parameters) ---
  struct RunSelector {
    iDist @0 :Int32;
    iRun @1 :Int32;
    sepDists @2 :List(Float64);
  }
  runSelector @16 :RunSelector;

  cellDimensions @17 :List(Float64);
}
