// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

// Highway SIMD kernel for the squared exponential covariance:
//   C[i] = magnSigma2 * exp(-0.5 * d[i]^2)
//   C[i] = (|C[i]| > eps) ? C[i] : 0
//
// Fuses the exp + truncation into a single SIMD pass.

#ifndef GPR_COVARIANCE_SEXPATCF_HWY_H_
#define GPR_COVARIANCE_SEXPATCF_HWY_H_

#ifdef USE_HIGHWAY

#include <hwy/highway.h>

namespace gpr {
namespace hwy_kernels {

// Compute C[i] = magnSigma2 * exp(-0.5 * d[i]^2), truncate to 0 if |C[i]| <= eps.
// d and C may alias (in-place is fine).
HWY_ATTR void se_kernel_exp_truncate(const double* HWY_RESTRICT d,
                                      double* HWY_RESTRICT C,
                                      double magnSigma2, double eps,
                                      int64_t count);

// Fused: compute C[i] = magnSigma2 * exp(-0.5 * d[i]), truncate to 0 if |C[i]| <= eps.
// Note: input d[i] is the SQUARED distance (not sqrt'd), so the exponent is -0.5*d[i].
// This avoids the intermediate sqrt + square that dist_at -> se_kernel uses.
HWY_ATTR void se_kernel_exp_truncate_sq(const double* HWY_RESTRICT d_sq,
                                         double* HWY_RESTRICT C,
                                         double magnSigma2, double eps,
                                         int64_t count);

}  // namespace hwy_kernels
}  // namespace gpr

#endif  // USE_HIGHWAY
#endif  // GPR_COVARIANCE_SEXPATCF_HWY_H_
