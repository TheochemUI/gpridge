// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifdef USE_HIGHWAY

// clang-format off
// Highway dynamic-dispatch: foreach_target.h re-includes this TU per
// SIMD target; the local header MUST come after it or every target
// namespace sees a stale single-target definition (redefinition errors).
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "gpr/auxiliary/DistanceHwy.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "DistanceHwy.h"
// clang-format on

HWY_BEFORE_NAMESPACE();
namespace gpr {
namespace hwy_kernels {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void AccumulateInvrDiffSq(double* HWY_RESTRICT dist,
                          const double* HWY_RESTRICT src, double broadcast_val,
                          double scale, int64_t count)
{
    const hn::ScalableTag<double> d;
    const size_t N = hn::Lanes(d);

    const auto v_bcast = hn::Set(d, broadcast_val);
    const auto v_scale = hn::Set(d, scale);

    // Every lane computes dist + (scale * diff) * diff with separate
    // roundings, the expression of the scalar tail below and of the
    // non-Highway loops in Distance.cpp. MulAdd would round once on FMA
    // targets, and scale * (diff * diff) rounds differently, so either would
    // make the result follow the element count and the dispatched target.
    size_t i = 0;
    for (; i + N <= static_cast<size_t>(count); i += N) {
        auto v_src = hn::LoadU(d, src + i);
        auto v_dist = hn::LoadU(d, dist + i);
        auto v_diff = hn::Sub(v_bcast, v_src);
        v_dist = hn::Add(v_dist, hn::Mul(hn::Mul(v_scale, v_diff), v_diff));
        hn::StoreU(v_dist, d, dist + i);
    }

    // Scalar tail
    for (; i < static_cast<size_t>(count); ++i) {
        double diff = broadcast_val - src[i];
        dist[i] += scale * diff * diff;
    }
}

void RecipSqrtInplace(double* HWY_RESTRICT r2, int64_t count)
{
    const hn::ScalableTag<double> d;
    const size_t N = hn::Lanes(d);
    const auto one = hn::Set(d, 1.0);
    const auto min_r2 = hn::Set(d, kMinPairDistanceSq);

    size_t i = 0;
    for (; i + N <= static_cast<size_t>(count); i += N) {
        const auto v = hn::LoadU(d, r2 + i);
        const auto clamped = hn::IfThenElse(hn::Lt(v, min_r2), min_r2, v);
        hn::StoreU(hn::Div(one, hn::Sqrt(clamped)), d, r2 + i);
    }
    // Tail through the same operations. Div and Sqrt are correctly rounded
    // under IEEE-754, so unlike the exp kernels the scalar form would agree
    // here anyway; keeping one path makes that independent of the reader
    // knowing which operations carry that guarantee.
    if (i < static_cast<size_t>(count)) {
        const size_t rem = static_cast<size_t>(count) - i;
        const auto v = hn::LoadN(d, r2 + i, rem);
        const auto clamped = hn::IfThenElse(hn::Lt(v, min_r2), min_r2, v);
        hn::StoreN(hn::Div(one, hn::Sqrt(clamped)), d, r2 + i, rem);
    }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwy_kernels
}  // namespace gpr
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace gpr {
namespace hwy_kernels {

HWY_EXPORT(AccumulateInvrDiffSq);
HWY_EXPORT(RecipSqrtInplace);

void recip_sqrt_inplace(double* HWY_RESTRICT r2, int64_t count)
{
    HWY_DYNAMIC_DISPATCH(RecipSqrtInplace)(r2, count);
}

void accumulate_invr_diff_sq(double* HWY_RESTRICT dist,
                             const double* HWY_RESTRICT src,
                             double broadcast_val, double scale, int64_t count)
{
    HWY_DYNAMIC_DISPATCH(AccumulateInvrDiffSq)
    (dist, src, broadcast_val, scale, count);
}

}  // namespace hwy_kernels
}  // namespace gpr
#endif  // HWY_ONCE

#endif  // USE_HIGHWAY
