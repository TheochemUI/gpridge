// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifdef USE_HIGHWAY

#define GPR_ALLOW_FMA 1  // tmp: FMA-on robustness test at nugget=1e-4 -- REVERT

// Forbid fused multiply-add in this TU: the scalar gradient path is compiled
// for the conda-forge -march=nocona baseline (no FMA), so a contracted FMA in
// the AVX2/AVX-512 Highway targets would diverge from it. The NEB trajectory
// is FP-sensitive (a tiny per-block difference cascades into a different outer
// count), so this kernel must match the scalar bit-for-bit, not just within
// tolerance.
// Define GPR_ALLOW_FMA to build the FMA-on variant (for the conditioning
// robustness experiment: a well-conditioned kernel should tolerate the 1-ULP
// fused-vs-unfused difference and stay on the same NEB trajectory).
#ifndef GPR_ALLOW_FMA
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
#endif

#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "gpr/auxiliary/GradientHwy.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "GradientHwy.h"

HWY_BEFORE_NAMESPACE();
namespace gpr {
namespace hwy_kernels {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Bit-identical to the scalar evaluateValueInDerivativeField path: every
// product is a separate Mul (no fused multiply-add), the accumulation a
// separate Add, matching ((-4*l2rec)*val1)*val2 then D += deriv exactly.
void AccumulateGradientBlocks(double* HWY_RESTRICT d1_row,
                              double* HWY_RESTRICT d2_row,
                              double* HWY_RESTRICT d12_row,
                              const double* HWY_RESTRICT invr2,
                              const double* HWY_RESTRICT deriv2, double c,
                              double deriv_x1, double invr1, int64_t count)
{
    // Any subset of the three field rows may be active (null => skip), since
    // calculateDerivativesDiffDim drives calculateGradientBetweenMovingAtoms
    // one field at a time. The null-checks are loop-invariant (hoisted).
    const double c1 = c * deriv_x1;  // (-4*l2rec)*deriv_x1, matches scalar
    const hn::ScalableTag<double> d;
    const size_t N = hn::Lanes(d);

    const auto v_c = hn::Set(d, c);
    const auto v_c1 = hn::Set(d, c1);
    const auto v_invr1 = hn::Set(d, invr1);

    size_t m = 0;
    for (; m + N <= static_cast<size_t>(count); m += N) {
        const auto v_invr2 = hn::LoadU(d, invr2 + m);
        const auto v_rdiff = hn::Sub(v_invr1, v_invr2);  // invr1 - invr2[m]

        if (d1_row != nullptr) {
            // D1 += c1 * r_diff
            auto v_d1 = hn::LoadU(d, d1_row + m);
            v_d1 = hn::Add(v_d1, hn::Mul(v_c1, v_rdiff));
            hn::StoreU(v_d1, d, d1_row + m);
        }
        if (d12_row != nullptr) {
            // D12 += c1 * deriv2[m]
            const auto v_deriv2 = hn::LoadU(d, deriv2 + m);
            auto v_d12 = hn::LoadU(d, d12_row + m);
            v_d12 = hn::Add(v_d12, hn::Mul(v_c1, v_deriv2));
            hn::StoreU(v_d12, d, d12_row + m);
        }
        if (d2_row != nullptr) {
            // D2 += (c * (-r_diff)) * deriv2[m]
            const auto v_deriv2 = hn::LoadU(d, deriv2 + m);
            const auto v_negrdiff = hn::Neg(v_rdiff);  // -r_diff_rec
            auto v_d2 = hn::LoadU(d, d2_row + m);
            v_d2 = hn::Add(v_d2, hn::Mul(hn::Mul(v_c, v_negrdiff), v_deriv2));
            hn::StoreU(v_d2, d, d2_row + m);
        }
    }

    // Scalar tail (identical arithmetic order to the SIMD body and the scalar
    // evaluateValueInDerivativeField path).
    for (; m < static_cast<size_t>(count); ++m) {
        const double rdiff = invr1 - invr2[m];
        if (d1_row != nullptr) d1_row[m] += c1 * rdiff;
        if (d12_row != nullptr) d12_row[m] += c1 * deriv2[m];
        if (d2_row != nullptr) d2_row[m] += (c * (-rdiff)) * deriv2[m];
    }
}

}  // namespace HWY_NAMESPACE
}  // namespace hwy_kernels
}  // namespace gpr
HWY_AFTER_NAMESPACE();

#if HWY_ONCE
namespace gpr {
namespace hwy_kernels {

HWY_EXPORT(AccumulateGradientBlocks);

void accumulate_gradient_blocks(double* HWY_RESTRICT d1_row,
                                double* HWY_RESTRICT d2_row,
                                double* HWY_RESTRICT d12_row,
                                const double* HWY_RESTRICT invr2,
                                const double* HWY_RESTRICT deriv2, double c,
                                double deriv_x1, double invr1, int64_t count)
{
    HWY_DYNAMIC_DISPATCH(AccumulateGradientBlocks)
    (d1_row, d2_row, d12_row, invr2, deriv2, c, deriv_x1, invr1, count);
}

}  // namespace hwy_kernels
}  // namespace gpr
#endif  // HWY_ONCE

#endif  // USE_HIGHWAY
