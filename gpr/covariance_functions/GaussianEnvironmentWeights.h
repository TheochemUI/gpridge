// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

namespace gpr::detail {

/// Coefficients for a Gaussian energy kernel and its log-length derivative.
/// Cartesian derivatives apply the environment Jacobians separately.
struct GaussianEnvironmentWeights {
    double distance;
    double kernel;

    constexpr double energy(bool derivative) const noexcept
    {
        return derivative ? distance : 1.0;
    }
    constexpr double gradient(bool derivative) const noexcept
    {
        return derivative ? distance - 2.0 : 1.0;
    }
    constexpr double product(bool derivative) const noexcept
    {
        return derivative ? distance - 4.0 : 1.0;
    }
};

}  // namespace gpr::detail
