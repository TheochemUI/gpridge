# Enzyme automatic-differentiation findings

This records the November 2026 investigation of an opt-in Enzyme derivative
backend. It is a findings document, not a supported build mode: no production
path selects Enzyme.

## Toolchain result

Enzyme itself works with the tested compiler:

- LLVM and Clang: Ubuntu 18.1.3
- Enzyme: v0.0.311, commit `0231d1a774492d524955c6b952f5a92edeced679`
- plugin: `ClangEnzyme-18.so`

Enzyme was built from source because its releases do not contain binary
assets. The Ubuntu LLVM development package also required `libzstd-dev`; the
compiler selected the installed GCC 14 runtime, so `libstdc++-14-dev` was
required as well.

The following checks passed:

1. reverse differentiation of a scalar radial;
2. a forward-over-reverse Hessian-vector product;
3. a library-only gpridge build with Clang and the plugin loaded into every
   C++ translation unit.

Run the first two checks in one CI-style probe:

```sh
CLANG=clang-18 \
ENZYME_PLUGIN=/path/to/ClangEnzyme-18.so \
scripts/check_enzyme_toolchain.sh
```

The plugin and Clang must have the same LLVM major version. `LLDEnzyme` was
also built, but `ClangEnzyme` is the better fit for this project: it transforms
the marked derivative calls in their translation unit and does not require
whole-program LTO across the project's shared-library and plugin boundaries.

## Derivative inventory

The current implementation does not expose the requested derivative graph as
one plain kernel value function.

| Derivative | Hand-written implementation | What Enzyme can generate |
|---|---|---|
| Squared-exponential chart EE/EG/GE/GG blocks and log-length derivatives | `ManifoldEnergyForceKernel::covarianceEntry` and `visitJointEnergyGradientCovariance` | The scalar radial derivatives, after chart coordinates and Jacobians have already been supplied |
| Matérn 5/2 chart EE/EG/GE/GG blocks | `Matern52::covariance` | The radial gradient and mixed Hessian, after chart coordinates and Jacobians have already been supplied |
| Generic stationary chart blocks | `StationaryChartKernel::entry` | A concrete radial's derivatives; virtual or runtime-selected radials still need an Enzyme-visible specialization |
| Inverse-distance values, Jacobians, and directional Hessians | `PairCutoff`, `radialPairFeatures`, `Gradient::calculateDerivatives*`, and `InverseDistanceDescriptor` | A standalone `1/r` or cutoff radial; pair enumeration, minimum-image displacement, sparse pair alignment, and pullback assembly remain outside that scalar |
| Sexpat joint blocks | `assembleRadialPairCovariance` and `SexpatCF::ginput2`, `ginput3`, and `ginput4` | Individual scalar pair contributions, not pair vocabulary alignment or observation-block assembly |
| Optimized pair-local Sexpat blocks | `pairlocal::TileEvaluator` and `pairlocal::buildGeometry` | Per-feature scalar jets, not cached geometry, compensated contractions, MPI ownership, or tile scattering |
| Additive inverse-distance pair blocks | `configurationPairBlocks`, `pairTermWeights`, and `AdditivePairKernel::meanHessianVector` | One pair radial and its HVP, not scattering to moving/frozen Cartesian atoms |
| SOAP/environment blocks | `SpeciesEnvironmentKernel::environmentBlocks` and `GaussianEnvironmentWeights` | The Gaussian in descriptor space, not the descriptor's Cartesian derivatives |
| Internal-coordinate pullback | `InternalCoordinateSet::jacobian`, `primitiveGradient`, and `Pullback::meanHessianVector` | The scalar chart kernel; chart Jacobians and chart curvature remain separate |
| Geodesic heat, conditioned, and summed kernels | `GeodesicHeatEnergyForceKernel`, `ConditionedKernel`, and `Sum` | Scalar summand jets only; path softmax curvature, Schur conditioning, and operator composition remain explicit |
| Local Cartesian GP blocks | `LocalCartesianGP::kernelBlock` | The Euclidean squared-exponential derivatives; local-coordinate reduction and observation-block layout remain explicit |
| Posterior-mean Hessian action | `Sexpat::prepareMeanHessian`, `Pullback::meanHessianVector`, `SpeciesEnvironmentKernel::applyMeanHessianBasis`, and the HSSVD helpers in `Decompose.cpp` | An HVP for a self-contained scalar posterior mean, if all descriptors and contractions are in the differentiated function |
| C API Hessian and action | `gpr_model_predict_hessian` and `gpr_model_predict_hessian_action` | Nothing additional; these functions validate arguments and apply the prepared kernel-level operator |

The posterior path starts at
`GaussianProcessRegression::prepareMeanHessian` in
`gpr/ml/gp/ActivePosterior.cpp`. It selects active-posterior, exact MAP,
HSSVD, or finite-difference fallbacks. `gpr_model_predict_hessian_action`
only maps C buffers and invokes that selected action. Differentiating the C
wrapper would therefore differentiate control and buffer orchestration, not
replace the kernel chain rules.

## Blocking boundary

The SOAP descriptor is evaluated by Featomic, a separately built C++ shared
library. `FeatomicEnvironmentDescriptor::evaluate` asks Featomic for values
and its `"positions"` gradient, then stores those explicit Jacobians.
`SpeciesEnvironmentKernel` consumes those Jacobians. Enzyme cannot
differentiate through that binary call because the function body is not in the
LLVM module. LLD-based whole-program differentiation does not help when the
dependency is still a prebuilt shared object.

The inverse-distance route has the same structural issue inside this
repository: minimum-image displacement and pair-vocabulary construction occur
before the scalar covariance, and their first and second derivatives are
stored in `CutoffPairFeature`. The HSSVD path consumes those stored tensors.
Applying Enzyme only to the final Gaussian would leave the descriptor chain
rules in place.

Consequently a partial backend could replace radial formulas while retaining
all descriptor pullbacks, chart curvature, pair scattering, posterior
contractions, and fallback stencils. That does not satisfy the stated goal
that new kernels and descriptors avoid hand-written chain rules, and it would
create two derivative implementations without covering every requested
kernel and descriptor path.

## What must change before integration

One of these interfaces is needed:

1. descriptor providers expose an Enzyme-visible scalar implementation,
   compiled with matching LLVM and linked into the differentiated module; or
2. descriptor providers expose stable value/JVP/VJP/HVP operations, with
   Enzyme custom derivatives registered for the opaque calls.

The same boundary should cover minimum-image displacement and sparse pair
alignment. Once that contract exists, a small scalar kernel API can be
differentiated for EE, EG, GE, GG, hyperparameter derivatives, and
forward-over-reverse posterior HVPs while the existing MPI ownership and
matrix assembly remain ordinary C++.

No Enzyme numerical comparison, finite-difference acceptance test, or
44-cell determinism claim is made here because no production derivative was
switched. The default implementation is unchanged.
