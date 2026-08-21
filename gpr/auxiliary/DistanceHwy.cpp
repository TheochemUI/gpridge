// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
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

    // Mul then Add, not MulAdd. MulAdd contracts to a single FMA on every
    // target that has one, which rounds once where the scalar tail below and
    // the non-Highway path in Distance.cpp round twice. The build pins
    // -ffp-contract=off for exactly this reason (see meson.build): the GP
    // solve is ill-conditioned enough that an FMA-level difference moves the
    // posterior variance by percent and flips borderline convergence
    // verdicts. Keeping the vector body at two roundings makes it agree with
    // the scalar path bit for bit, so the result no longer depends on the
    // element count or the dispatched SIMD target.
    size_t i = 0;
    for (; i + N <= static_cast<size_t>(count); i += N) {
        auto v_src = hn::LoadU(d, src + i);
        auto v_dist = hn::LoadU(d, dist + i);
        auto v_diff = hn::Sub(v_bcast, v_src);
        auto v_sq = hn::Mul(v_diff, v_diff);
        v_dist = hn::Add(v_dist, hn::Mul(v_scale, v_sq));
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

    size_t i = 0;
    for (; i + N <= static_cast<size_t>(count); i += N) {
        const auto v = hn::LoadU(d, r2 + i);
        hn::StoreU(hn::Div(one, hn::Sqrt(v)), d, r2 + i);
    }
    // Tail through the same operations. Div and Sqrt are correctly rounded
    // under IEEE-754, so unlike the exp kernels the scalar form would agree
    // here anyway; keeping one path makes that independent of the reader
    // knowing which operations carry that guarantee.
    if (i < static_cast<size_t>(count)) {
        const size_t rem = static_cast<size_t>(count) - i;
        const auto v = hn::LoadN(d, r2 + i, rem);
        hn::StoreN(hn::Div(one, hn::Sqrt(v)), d, r2 + i, rem);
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
