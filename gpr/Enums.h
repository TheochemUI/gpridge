// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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

// SCG selects rgmin's scaled conjugate gradient. MAP_LBFGS selects
// rgmin's L-BFGS. RGMIN_SCG is the same rgmin SCG loop; RGMIN_OPT
// selects the rgmin method set with setRgminMethod. Values are not
// renumbered.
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
enum class HyperparameterObjectiveMode { NLML, LOO, LOCAL_LOO };

}  // namespace gpr

#endif /* GPR_ENUMS_H_ */
