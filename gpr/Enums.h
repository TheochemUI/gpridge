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

/// Kernel-Cholesky approximation backend selector for the per-call
/// dense Cholesky path inside evaluateEnergyAndGradientLocal (the
/// SVGD per-particle oracle). The LAPLACE-INLA mixture math, the
/// SVGD update rule, and the BMA grid integration are unchanged
/// across modes; only the n_obs x n_obs Cholesky differs.
///
///   NONE    -- exact dense Eigen LLT. Suite-default, bit-equivalent
///              to pre-approx behaviour.
///   HODLR   -- hierarchical off-diagonal low-rank factorisation
///              (Ambikasaran-Darve 2013) with Hutchinson stochastic
///              trace estimator on the gradient. O(n log^2 n) solve
///              plus N=10-30 probes for the trace term, scaling
///              O(N n log^2 n) per gradient component vs dense O(n^3).
///   NYSTROM -- Nystrom subset-of-data approximation (Williams-
///              Seeger 2001) with the Sherman-Morrison-Woodbury
///              identity collapsing the n x n inverse onto an
///              m x m Cholesky on K_mm + K_nm^T K_nm / sigma^2.
///              Inducing points selected via farthest-point sampling
///              on the rows of x_full. Cost: O(n m^2 + m^3) for
///              the assemble + factor, O(n m) per solve. Titsias
///              2009 VFE bound (proved in
///              python/tests/test_sympy_kernel_approximations.py::A2)
///              gives -F <= -NLML, with strict gap when m < n.
enum class ApproxMode { NONE, HODLR, NYSTROM };

enum class HyperparameterOptimizationMode { SCG, INLA };

}  // namespace gpr

#endif /* GPR_ENUMS_H_ */
