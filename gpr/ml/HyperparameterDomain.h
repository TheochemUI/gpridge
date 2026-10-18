// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
#pragma once

#include "../numerics/PortableMath.h"

#include <Eigen/Core>
#include <cmath>
#include <limits>

#include "../../structures/Structures.h"

namespace gpr::detail {

// Packed hyperparameters are logarithms of positive kernel scales and noise.
// Reject a proposal before unpacking so the accepted covariance state survives
// an underflow, overflow, or non-finite optimizer trial.
inline bool logParametersAreRepresentable(const Eigen::VectorXd& theta)
{
    for (Eigen::Index j = 0; j < theta.size(); ++j) {
        const double value = numerics::exp(theta(j));
        if (!(value > 0.0) || !std::isfinite(value)) return false;
    }
    return true;
}

inline bool rejectInvalidHyperparameters(const Eigen::VectorXd& theta,
                                         EnergyAndGradient& result)
{
    if (logParametersAreRepresentable(theta)) return false;
    result.energy = std::numeric_limits<double>::infinity();
    result.gradient = Eigen::VectorXd::Zero(theta.size());
    return true;
}

}  // namespace gpr::detail
