// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifdef USE_HIGHWAY

// clang-format off
// Highway dynamic-dispatch: foreach_target.h re-includes this TU per SIMD
// target; the local header and math-inl MUST come after it or every target
// namespace sees a stale single-target definition (redefinition errors).
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "gpr/covariance_functions/SexpatCFHwy.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>
#include <hwy/contrib/math/math-inl.h>

#include <cmath>

#include "SexpatCFHwy.h"
// clang-format on

HWY_BEFORE_NAMESPACE();
namespace gpr {
namespace hwy_kernels {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

void SeKernelExpTruncate(const double* HWY_RESTRICT d, double* HWY_RESTRICT C,
                         double magnSigma2, double eps, int64_t count)
{
    const hn::ScalableTag<double> tag;
    const size_t N = hn::Lanes(tag);

    const auto v_sigma2 = hn::Set(tag, magnSigma2);
    const auto v_neg_half = hn::Set(tag, -0.5);
    const auto v_eps = hn::Set(tag, eps);

    size_t i = 0;
    for (; i + N <= static_cast<size_t>(count); i += N) {
        auto v_d = hn::LoadU(tag, d + i);
        // -0.5 * d^2
        auto v_arg = hn::Mul(v_neg_half, hn::Mul(v_d, v_d));
        // magnSigma2 * exp(arg)
        auto v_exp = hn::Mul(v_sigma2, hn::Exp(tag, v_arg));
        // Truncate: if |v_exp| <= eps, set to 0
        auto v_abs = hn::Abs(v_exp);
        auto mask = hn::Gt(v_abs, v_eps);
        auto v_result = hn::IfThenElseZero(mask, v_exp);
        hn::StoreU(v_result, tag, C + i);
    }

    // Tail through the same vector path. A scalar std::exp here would answer
    // a different implementation than hn::Exp above: measured on this host
    // they disagree in the last bit on roughly one input in sixteen, so which
    // value an element received depended on whether it landed in the body or
    // the tail, i.e. on count % Lanes. The GP solve amplifies a 1-ulp
    // difference by several orders of magnitude (the composition-trace
    // hyperparameter moves in the third digit for a 1e-12 input change), so
    // the two paths have to be the same path.
    if (i < static_cast<size_t>(count)) {
        const size_t rem = static_cast<size_t>(count) - i;
        auto v_d = hn::LoadN(tag, d + i, rem);
        auto v_arg = hn::Mul(v_neg_half, hn::Mul(v_d, v_d));
        auto v_exp = hn::Mul(v_sigma2, hn::Exp(tag, v_arg));
        auto v_abs = hn::Abs(v_exp);
        auto mask = hn::Gt(v_abs, v_eps);
        auto v_result = hn::IfThenElseZero(mask, v_exp);
        hn::StoreN(v_result, tag, C + i, rem);
    }
}

void SeKernelExpTruncateSq(const double* HWY_RESTRICT d_sq,
                           double* HWY_RESTRICT C, double magnSigma2,
                           double eps, int64_t count)
{
    const hn::ScalableTag<double> tag;
    const size_t N = hn::Lanes(tag);

    const auto v_sigma2 = hn::Set(tag, magnSigma2);
    const auto v_neg_half = hn::Set(tag, -0.5);
    const auto v_eps = hn::Set(tag, eps);

    size_t i = 0;
    for (; i + N <= static_cast<size_t>(count); i += N) {
        auto v_dsq = hn::LoadU(tag, d_sq + i);
        // -0.5 * d_sq (input is already squared)
        auto v_arg = hn::Mul(v_neg_half, v_dsq);
        auto v_exp = hn::Mul(v_sigma2, hn::Exp(tag, v_arg));
        auto v_abs = hn::Abs(v_exp);
        auto mask = hn::Gt(v_abs, v_eps);
        auto v_result = hn::IfThenElseZero(mask, v_exp);
        hn::StoreU(v_result, tag, C + i);
    }

    // Same reasoning as SeKernelExpTruncate: the tail must go through
    // hn::Exp, not std::exp, or the result depends on count % Lanes.
    if (i < static_cast<size_t>(count)) {
        const size_t rem = static_cast<size_t>(count) - i;
        auto v_dsq = hn::LoadN(tag, d_sq + i, rem);
        auto v_arg = hn::Mul(v_neg_half, v_dsq);
        auto v_exp = hn::Mul(v_sigma2, hn::Exp(tag, v_arg));
        auto v_abs = hn::Abs(v_exp);
        auto mask = hn::Gt(v_abs, v_eps);
        auto v_result = hn::IfThenElseZero(mask, v_exp);
        hn::StoreN(v_result, tag, C + i, rem);
    }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwy_kernels
}  // namespace gpr
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace gpr {
namespace hwy_kernels {

HWY_EXPORT(SeKernelExpTruncate);
HWY_EXPORT(SeKernelExpTruncateSq);

void se_kernel_exp_truncate(const double* HWY_RESTRICT d,
                            double* HWY_RESTRICT C, double magnSigma2,
                            double eps, int64_t count)
{
    HWY_DYNAMIC_DISPATCH(SeKernelExpTruncate)(d, C, magnSigma2, eps, count);
}

void se_kernel_exp_truncate_sq(const double* HWY_RESTRICT d_sq,
                               double* HWY_RESTRICT C, double magnSigma2,
                               double eps, int64_t count)
{
    HWY_DYNAMIC_DISPATCH(SeKernelExpTruncateSq)
    (d_sq, C, magnSigma2, eps, count);
}

}  // namespace hwy_kernels
}  // namespace gpr
#endif  // HWY_ONCE

#endif  // USE_HIGHWAY
