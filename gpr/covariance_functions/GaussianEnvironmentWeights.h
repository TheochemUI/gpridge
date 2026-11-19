// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

// The work items run on the host everywhere. A device compiler that also
// builds them for its own execution space needs the portability qualifier.
#ifndef GPR_ENVIRONMENT_FUNCTION
#if defined(__CUDACC__) || defined(__HIPCC__)
#define GPR_ENVIRONMENT_FUNCTION __host__ __device__
#else
#define GPR_ENVIRONMENT_FUNCTION
#endif
#endif

namespace gpr::detail {

/// Coefficients for a Gaussian energy kernel and its log-length derivative.
/// Cartesian derivatives apply the environment Jacobians separately.
struct GaussianEnvironmentWeights {
    double distance;
    double kernel;

    GPR_ENVIRONMENT_FUNCTION constexpr double energy(
        bool derivative) const noexcept
    {
        return derivative ? distance : 1.0;
    }
    GPR_ENVIRONMENT_FUNCTION constexpr double gradient(
        bool derivative) const noexcept
    {
        return derivative ? distance - 2.0 : 1.0;
    }
    GPR_ENVIRONMENT_FUNCTION constexpr double product(
        bool derivative) const noexcept
    {
        return derivative ? distance - 4.0 : 1.0;
    }
};

}  // namespace gpr::detail
