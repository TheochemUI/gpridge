// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Háskóli Íslands
// See LICENSE for details.

/*
 * Enums.h
 *
 *  Created on: 22 Sep 2020
 *      Author: Maxim Masterov
 *     Company: SURFSara
 */

#ifndef GPR_ENUMS_H_
#define GPR_ENUMS_H_

enum Potentials { POTENTIAL_GP, POTENTIAL_TEST1, POTENTIAL_TEST2 };

enum OptionsForGradCalculation {
    D1 = 0b00000001,
    D2 = 0b00000010,
    D12 = 0b00000100,

    D1_pt = 0b00010000,
    D2_pt = 0b00100000,
    D12_pt = 0b01000000,
};

enum Directions { x = 0, y = 1, z = 2 };

enum OptimizationAlgorithms { SCG_opt, INLA_opt };

enum DimerAlgorithm { LBFGS_alg };

enum FrozenAndMovingAtoms {
    MOVING_ATOM = 0,
    FROZEN_ATOM = 1,
};

enum DebugLevels {
    DEBUG_L0 = 0,
    DEBUG_L1 = 1,
    DEBUG_L2 = 2,  // Write out after each outer loop
    DEBUG_L3 = 3,  // Write out after each inner relaxation loop
};

enum class DistanceMetricType { MAX_1D_LOG, RMSD, EMD };

enum class ConvergenceNormType { L2_NORM, LINF_NORM, MAX_FORCE_ON_ATOM };

namespace gpr {

// RGMIN_SCG carries the same MAP penalty as the in-tree SCG with the
// loop in rgmin, and is only selectable in a build that links it.
enum class HyperparameterOptimizationMode {
    SCG,
    INLA,
    MAP_LBFGS,
    RGMIN_SCG,
    RGMIN_OPT
};
// NLML: global marginal likelihood over the full training kernel.
// LOO: global leave-one-out predictive density (HS-SVD Woodbury shortcut,
//      one joint factorization of the full (K+sigma2 I)).
// LOCAL_LOO: leave-one-out predictive density where each held-out
//      geometry is conditioned ONLY on its own kernel-metric neighborhood
//      (see evaluateLocalNeighborhoodLooEnergyAndGradientFromGeometry) --
//      embarrassingly parallel small dense solves, no HS-SVD dependency.
// LOO_FORCE is the Sundararajan–Keerthi block score on the force rows
// of each geometry. It is appended so the integer values of NLML, LOO
// and LOCAL_LOO stay what the C API already publishes.
enum class HyperparameterObjectiveMode { NLML, LOO, LOCAL_LOO, LOO_FORCE };

// One switch for the hyperparameter estimator used by every search.
// MLE is the type-II fit already wired through the selected optimizer.
// The others are opt-in: a search enables one only when it is named.
enum class HyperparameterEstimator {
    MLE,
    MAP,
    LOO,
    LOO_FORCE,
    MARGINAL,
    INLA,
    INLA_SKEW,
    PHYSICS
};

inline bool isGlobalLooObjective(HyperparameterObjectiveMode mode) noexcept
{
    return mode == HyperparameterObjectiveMode::LOO ||
           mode == HyperparameterObjectiveMode::LOO_FORCE;
}

}  // namespace gpr

#endif /* GPR_ENUMS_H_ */
