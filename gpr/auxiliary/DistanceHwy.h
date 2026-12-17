// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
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

// Minimum squared pair distance floor shared with aux::Distance so SIMD and
// scalar inverse-distance paths agree bit-for-bit on coincident / MIC-self
// pairs.
inline constexpr double kMinPairDistance = 1.0e-9;
inline constexpr double kMinPairDistanceSq =
    kMinPairDistance * kMinPairDistance;

// In-place inverse square root over a contiguous batch:
//   r2[i] <- 1/sqrt(r2[i] < kMinPairDistanceSq ? kMinPairDistanceSq : r2[i]).
// dist_at computes one of these per (atom pair, configuration) and did it
// scalar, which is the expensive part of the distance assembly. Bit-identical
// to 1.0/std::sqrt: IEEE-754 requires both sqrt and divide to be correctly
// rounded, so vsqrtpd/vdivpd and the scalar forms agree exactly, and the
// result does not depend on how many elements are in the batch.
HWY_ATTR void recip_sqrt_inplace(double* HWY_RESTRICT r2, int64_t count);

}  // namespace hwy_kernels
}  // namespace gpr

#endif  // USE_HIGHWAY
#endif  // GPR_AUXILIARY_DISTANCE_HWY_H_
