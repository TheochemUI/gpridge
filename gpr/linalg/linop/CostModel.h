// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Operation counts that decide between the dense Cholesky backend and the
// preconditioned Krylov backend for one evaluation of the hyperparameter
// objective and its gradient. No order cutoff appears: the choice follows
// from the order, the cost of one operator action, the noise floor, the
// pivot residual curve and the tolerance the optimizer needs.

#ifndef GPR_LINALG_LINOP_COST_MODEL_H_
#define GPR_LINALG_LINOP_COST_MODEL_H_

#include <Eigen/Core>
#include <vector>

namespace gpr::linalg::linop {

/// potrf, the explicit inverse as cholesky_inverse forms it (a triangular
/// solve against the identity and the Gram of the result), two
/// substitutions, and one dense contraction per hyperparameter.
[[nodiscard]] double denseObjectiveFlops(Eigen::Index order,
                                         Eigen::Index hyperparameters);

struct KrylovObjectiveInputs {
    Eigen::Index order = 0;
    Eigen::Index hyperparameters = 0;
    double matvec_flops = 0.0;  ///< one operator action on one column
    double column_flops = 0.0;  ///< one column read while pivoting
    double noise_floor = 0.0;   ///< smallest added diagonal entry
    double relative_tolerance = 0.0;
    Eigen::Index probes = 0;
    /// Bound on tr(A0 - F_r F_r^T) by rank r = 0, 1, ...
    std::vector<double> residual_trace;
};

struct KrylovPlan {
    Eigen::Index rank = 0;
    double iterations = 0.0;
    double flops = 0.0;
};

/// Krylov cost at one preconditioner rank: pivots, the block CG on the data
/// and the probes, and the probe contractions replacing the dense ones.
[[nodiscard]] double krylovObjectiveFlops(const KrylovObjectiveInputs& in,
                                          Eigen::Index rank);

/// The cheapest rank on the residual curve, among ranks whose pivots cost
/// less than a full Cholesky.
[[nodiscard]] KrylovPlan planKrylovObjective(const KrylovObjectiveInputs& in);

}  // namespace gpr::linalg::linop

#endif  // GPR_LINALG_LINOP_COST_MODEL_H_
