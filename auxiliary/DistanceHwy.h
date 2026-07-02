// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

// Highway SIMD-accelerated inner kernels for Distance::dist_at().
//
// These functions vectorize the innermost (n,m) accumulation loop:
//   dist(n,m) += two_s2 * (invr_ij_1 - invr2[m])^2
//
// The scalar fallback uses Eigen; the SIMD path uses Highway for portable
// AVX2/AVX-512/NEON acceleration on the pre-computed invr2 vector.

#ifndef GPR_AUXILIARY_DISTANCE_HWY_H_
#define GPR_AUXILIARY_DISTANCE_HWY_H_

#ifdef USE_HIGHWAY

#include <hwy/highway.h>

namespace gpr {
namespace hwy_kernels {

// Accumulate squared differences into dist row:
//   dist[m] += scale * (broadcast_val - src[m])^2
// for m in [0, count).
HWY_ATTR void accumulate_invr_diff_sq(double* HWY_RESTRICT dist,
                                       const double* HWY_RESTRICT src,
                                       double broadcast_val, double scale,
                                       int64_t count);

}  // namespace hwy_kernels
}  // namespace gpr

#endif  // USE_HIGHWAY
#endif  // GPR_AUXILIARY_DISTANCE_HWY_H_
