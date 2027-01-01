// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include "../GaussianProcessRegression.h"

#ifdef GPR_LINALG_SCALAPACK
#include <array>
#include <vector>

#include "../../linalg/DistributedState.h"
#endif

namespace gpr {

struct GaussianProcessRegression::DistributedFactorState {
#ifdef GPR_LINALG_SCALAPACK
    std::vector<double> hssvd_objective_pending_owned;
    std::array<int, 9> hssvd_objective_pending_descriptor{};
    // True when member L represents the process-wide ScaLAPACK cached
    // Cholesky factor instead of an Eigen dense factor.
    bool training_cholesky_is_distributed = false;
    linalg::DistributedState::CholeskyFactorSnapshot parked_training_cholesky;
    /// What the cached distributed factor represents: the tiled design
    /// rows, the constant-kernel update vector, the per-row likelihood
    /// variance and the kernel parameters. A rebuild whose design extends
    /// these rows under the same parameters appends to the factor
    /// (O(n^2 k) for k new rows) instead of refactorizing (O(n^3)).
    struct DistributedFactorSignature {
        EigenMatrix rows;
        Eigen::VectorXd indices;
        Eigen::VectorXd constant;
        // Local entries of the first covariance column before the
        // constant update. The other ranks contribute zero at each entry.
        Eigen::VectorXd reference_column;
        Eigen::VectorXd noise;
        Eigen::VectorXd theta;
        AtomsConfiguration kernel_configuration;
        double far_field_radius = 0.0;
        Eigen::Index observations = 0;
        double configured_jitter = 0.0;
        double jitter = 0.0;
        double nugget_coefficient = 0.0;
        bool valid = false;
    } distributed_factor_signature;
#endif
};

}  // namespace gpr
