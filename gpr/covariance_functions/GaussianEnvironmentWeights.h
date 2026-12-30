// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <cmath>
#include <cstdlib>
#include <cstring>

#if !defined(__CUDA_ARCH__) && !defined(__HIP_DEVICE_COMPILE__) && \
    !defined(__CUDACC__) && !defined(__HIPCC__) && !defined(__NVCOMPILER)
#if defined(__has_include)
#if __has_include(<rgsafemath_exp.h>)
#include <rgsafemath_exp.h>
#define GPR_ENVIRONMENT_USE_RGSAFEMATH_EXP 1
#endif
#endif
#endif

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

inline bool useMatern52EnvironmentKernel() noexcept
{
    static const bool enabled = [] {
        const char* env = std::getenv("GPR_ENVIRONMENT_MATERN52");
        return env != nullptr &&
               (std::strcmp(env, "1") == 0 || std::strcmp(env, "true") == 0 ||
                std::strcmp(env, "on") == 0);
    }();
    return enabled;
}

/// Coefficients for an isotropic radial environment kernel (squared-exponential
/// by default, or Bochner-Matern 5/2 when enabled) and its log-length
/// derivative. Cartesian derivatives apply the environment Jacobians
/// separately.
struct GaussianEnvironmentWeights {
    double distance;
    double kernel;
    bool matern52 = false;

    GPR_ENVIRONMENT_FUNCTION static double baseKernel(
        double magnitude_variance, double distance,
        bool matern52 = false) noexcept
    {
#ifdef GPR_ENVIRONMENT_USE_RGSAFEMATH_EXP
        if (!matern52)
            return magnitude_variance * rgsafemath_exp_scalar(-0.5 * distance);
        const double r = std::sqrt(5.0 * (distance > 0.0 ? distance : 0.0));
        return magnitude_variance * rgsafemath_exp_scalar(-r);
#else
        if (!matern52) return magnitude_variance * std::exp(-0.5 * distance);
        const double r = std::sqrt(5.0 * (distance > 0.0 ? distance : 0.0));
        return magnitude_variance * std::exp(-r);
#endif
    }

    GPR_ENVIRONMENT_FUNCTION double energy(bool derivative) const noexcept
    {
        if (!matern52) return derivative ? distance : 1.0;
        const double r = std::sqrt(5.0 * (distance > 0.0 ? distance : 0.0));
        return derivative ? (r * r * (1.0 + r)) / 3.0
                          : (1.0 + r + (r * r) / 3.0);
    }
    GPR_ENVIRONMENT_FUNCTION double gradient(bool derivative) const noexcept
    {
        if (!matern52) return derivative ? distance - 2.0 : 1.0;
        const double r = std::sqrt(5.0 * (distance > 0.0 ? distance : 0.0));
        constexpr double c = 5.0 / 3.0;
        return derivative ? c * (r * r - 2.0 * r - 2.0) : c * (1.0 + r);
    }
    GPR_ENVIRONMENT_FUNCTION double product(bool derivative) const noexcept
    {
        if (!matern52) return derivative ? distance - 4.0 : 1.0;
        const double r = std::sqrt(5.0 * (distance > 0.0 ? distance : 0.0));
        constexpr double c = 25.0 / 3.0;
        return derivative ? c * (r - 4.0) : c;
    }
};

}  // namespace gpr::detail
