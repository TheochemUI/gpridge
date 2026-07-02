// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifdef USE_HIGHWAY

// FMA is ALLOWED here. Earlier this TU forbade fused multiply-add because a
// contracted FMA in the AVX2/AVX-512 Highway targets diverges from the
// -march=nocona scalar path, and the NEB trajectory was FP-hypersensitive (a
// 1-ULP per-block difference cascaded into a different outer count). That
// hypersensitivity was a SYMPTOM of unbounded conditioning (jitter=0 + rescue
// ladder let cond(K) float to 1e6-1e8, so max|alpha|~1e6-1e8 amplified 1 ULP
// through the gates). With the principled bounded nugget (jitter=1e-4, cond
// ~1e4, max|alpha|~1e4) the trajectory is robust to the fused-vs-unfused
// difference -- verified on 01_hcn n8: FMA-on 24 outers / bar 2.1552 vs FMA-off
// 23 / 2.1556, and 8/18/36 all converge to the ~2.156 eOn reference. So FMA is
// re-enabled for the SIMD speedup. Define GPR_FORCE_NO_FMA to restore the
// contract-off pragma if a future bit-identical comparison needs it. See
// project_kernel_conditioning_diagnosis.
#ifdef GPR_FORCE_NO_FMA
#if defined(__clang__)
#pragma clang fp contract(off)
#elif defined(__GNUC__)
#pragma GCC optimize("fp-contract=off")
#endif
#endif

// clang-format off
// Highway dynamic-dispatch: foreach_target.h re-includes this TU per
// SIMD target; the local header MUST come after it (redefinitions
// otherwise).
#undef HWY_TARGET_INCLUDE
#define HWY_TARGET_INCLUDE "gpr/auxiliary/GradientHwy.cpp"
#include <hwy/foreach_target.h>
#include <hwy/highway.h>

#include "GradientHwy.h"
// clang-format on

#include <cmath>

HWY_BEFORE_NAMESPACE();
namespace gpr {
namespace hwy_kernels {
namespace HWY_NAMESPACE {

namespace hn = hwy::HWY_NAMESPACE;

// Mirrors the scalar evaluateValueInDerivativeField path: ((-4*l2rec)*val1)*
// val2 then D += deriv. The compiler may contract these Mul/Add into FMA on
// the AVX targets (see the FMA note above) -- safe under the bounded-nugget
// conditioning, which makes the trajectory robust to the 1-ULP difference.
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

// Vectorized inverse-distance precompute: invr[i] = 1/sqrt(r2[i]),
// deriv[i] = num[i] * invr[i]^3. The expensive transcendental (sqrt) and the
// reciprocal are done SIMD-wide over the contiguous r2/num arrays (the strided
// coordinate gather stays scalar in the caller, which is cheap loads+subs).
// Bit-identical to scalar 1.0/std::sqrt + the cube: hardware vsqrtpd and the
// division round identically to std::sqrt / scalar divide (IEEE round-nearest).
void RecipSqrtCube(double* HWY_RESTRICT invr, double* HWY_RESTRICT deriv,
                   const double* HWY_RESTRICT r2,
                   const double* HWY_RESTRICT num, int64_t count)
{
    const hn::ScalableTag<double> d;
    const size_t N = hn::Lanes(d);
    const auto one = hn::Set(d, 1.0);
    size_t i = 0;
    for (; i + N <= static_cast<size_t>(count); i += N) {
        const auto v_r2 = hn::LoadU(d, r2 + i);
        const auto v_invr = hn::Div(one, hn::Sqrt(v_r2));  // 1/sqrt(r2)
        hn::StoreU(v_invr, d, invr + i);
        const auto v_num = hn::LoadU(d, num + i);
        // ((num*invr)*invr)*invr -- LEFT-associated to match the scalar
        // num*invr*invr*invr exactly (pure muls, no FMA, bit-identical).
        const auto v_d =
            hn::Mul(hn::Mul(hn::Mul(v_num, v_invr), v_invr), v_invr);
        hn::StoreU(v_d, d, deriv + i);
    }
    for (; i < static_cast<size_t>(count); ++i) {
        const double invr_i = 1.0 / std::sqrt(r2[i]);
        invr[i] = invr_i;
        deriv[i] = num[i] * invr_i * invr_i * invr_i;
    }
}

// Batched variant: the same per-(n,m) accumulation, but the whole n1 x n2
// block in ONE call so the cross-TU dispatch/call overhead (perf: the per-n
// wrapper cost 3.5% > the 2.0% AVX2 work) is amortized over all rows. invr1 /
// deriv_x1 are precomputed per-row arrays; d*_data are the block bases with
// row stride d_cols (null => that field inactive). Bit-for-bit identical to
// the per-row AccumulateGradientBlocks (same ops, same order).
void AccumulateGradientBlocksBatched(
    double* HWY_RESTRICT d1_data, double* HWY_RESTRICT d2_data,
    double* HWY_RESTRICT d12_data, int64_t d_cols, int64_t n1,
    const double* HWY_RESTRICT invr1_arr,
    const double* HWY_RESTRICT deriv_x1_arr, const double* HWY_RESTRICT invr2,
    const double* HWY_RESTRICT deriv2, double c, int64_t n2)
{
    const hn::ScalableTag<double> d;
    const size_t N = hn::Lanes(d);
    const auto v_c = hn::Set(d, c);

    for (int64_t n = 0; n < n1; ++n) {
        const double c1 = c * deriv_x1_arr[n];
        const double invr1 = invr1_arr[n];
        const auto v_c1 = hn::Set(d, c1);
        const auto v_invr1 = hn::Set(d, invr1);
        double* HWY_RESTRICT d1_row = d1_data ? d1_data + n * d_cols : nullptr;
        double* HWY_RESTRICT d2_row = d2_data ? d2_data + n * d_cols : nullptr;
        double* HWY_RESTRICT d12_row =
            d12_data ? d12_data + n * d_cols : nullptr;

        size_t m = 0;
        for (; m + N <= static_cast<size_t>(n2); m += N) {
            const auto v_invr2 = hn::LoadU(d, invr2 + m);
            const auto v_rdiff = hn::Sub(v_invr1, v_invr2);
            if (d1_row != nullptr) {
                auto v = hn::LoadU(d, d1_row + m);
                v = hn::Add(v, hn::Mul(v_c1, v_rdiff));
                hn::StoreU(v, d, d1_row + m);
            }
            if (d12_row != nullptr) {
                const auto v_deriv2 = hn::LoadU(d, deriv2 + m);
                auto v = hn::LoadU(d, d12_row + m);
                v = hn::Add(v, hn::Mul(v_c1, v_deriv2));
                hn::StoreU(v, d, d12_row + m);
            }
            if (d2_row != nullptr) {
                const auto v_deriv2 = hn::LoadU(d, deriv2 + m);
                const auto v_negrdiff = hn::Neg(v_rdiff);
                auto v = hn::LoadU(d, d2_row + m);
                v = hn::Add(v, hn::Mul(hn::Mul(v_c, v_negrdiff), v_deriv2));
                hn::StoreU(v, d, d2_row + m);
            }
        }
        for (; m < static_cast<size_t>(n2); ++m) {
            const double rdiff = invr1 - invr2[m];
            if (d1_row != nullptr) d1_row[m] += c1 * rdiff;
            if (d12_row != nullptr) d12_row[m] += c1 * deriv2[m];
            if (d2_row != nullptr) d2_row[m] += (c * (-rdiff)) * deriv2[m];
        }
    }
}

void AccumulateGradientBlocksBatchedPairtype(
    double* HWY_RESTRICT d1_data, double* HWY_RESTRICT d2_data,
    double* HWY_RESTRICT d12_data, double* HWY_RESTRICT d1pt_data,
    double* HWY_RESTRICT d2pt_data, double* HWY_RESTRICT d12pt_data,
    int64_t d_cols, int64_t n1, const double* HWY_RESTRICT invr1_arr,
    const double* HWY_RESTRICT deriv_x1_arr, const double* HWY_RESTRICT invr2,
    const double* HWY_RESTRICT deriv2, double c, int64_t n2)
{
    const hn::ScalableTag<double> d;
    const size_t N = hn::Lanes(d);
    const auto v_c = hn::Set(d, c);

    for (int64_t n = 0; n < n1; ++n) {
        const double c1 = c * deriv_x1_arr[n];
        const double invr1 = invr1_arr[n];
        const auto v_c1 = hn::Set(d, c1);
        const auto v_invr1 = hn::Set(d, invr1);
        double* HWY_RESTRICT d1_row = d1_data ? d1_data + n * d_cols : nullptr;
        double* HWY_RESTRICT d2_row = d2_data ? d2_data + n * d_cols : nullptr;
        double* HWY_RESTRICT d12_row =
            d12_data ? d12_data + n * d_cols : nullptr;
        double* HWY_RESTRICT d1pt_row =
            d1pt_data ? d1pt_data + n * d_cols : nullptr;
        double* HWY_RESTRICT d2pt_row =
            d2pt_data ? d2pt_data + n * d_cols : nullptr;
        double* HWY_RESTRICT d12pt_row =
            d12pt_data ? d12pt_data + n * d_cols : nullptr;

        size_t m = 0;
        for (; m + N <= static_cast<size_t>(n2); m += N) {
            const auto v_invr2 = hn::LoadU(d, invr2 + m);
            const auto v_rdiff = hn::Sub(v_invr1, v_invr2);
            if (d1_row != nullptr || d1pt_row != nullptr) {
                const auto inc = hn::Mul(v_c1, v_rdiff);
                if (d1_row != nullptr) {
                    auto v = hn::LoadU(d, d1_row + m);
                    v = hn::Add(v, inc);
                    hn::StoreU(v, d, d1_row + m);
                }
                if (d1pt_row != nullptr) {
                    auto v = hn::LoadU(d, d1pt_row + m);
                    v = hn::Sub(v, inc);
                    hn::StoreU(v, d, d1pt_row + m);
                }
            }
            if (d12_row != nullptr || d12pt_row != nullptr ||
                d2_row != nullptr || d2pt_row != nullptr) {
                const auto v_deriv2 = hn::LoadU(d, deriv2 + m);
                if (d12_row != nullptr || d12pt_row != nullptr) {
                    const auto inc = hn::Mul(v_c1, v_deriv2);
                    if (d12_row != nullptr) {
                        auto v = hn::LoadU(d, d12_row + m);
                        v = hn::Add(v, inc);
                        hn::StoreU(v, d, d12_row + m);
                    }
                    if (d12pt_row != nullptr) {
                        auto v = hn::LoadU(d, d12pt_row + m);
                        v = hn::Sub(v, inc);
                        hn::StoreU(v, d, d12pt_row + m);
                    }
                }
                if (d2_row != nullptr || d2pt_row != nullptr) {
                    const auto inc =
                        hn::Mul(hn::Mul(v_c, hn::Neg(v_rdiff)), v_deriv2);
                    if (d2_row != nullptr) {
                        auto v = hn::LoadU(d, d2_row + m);
                        v = hn::Add(v, inc);
                        hn::StoreU(v, d, d2_row + m);
                    }
                    if (d2pt_row != nullptr) {
                        auto v = hn::LoadU(d, d2pt_row + m);
                        v = hn::Sub(v, inc);
                        hn::StoreU(v, d, d2pt_row + m);
                    }
                }
            }
        }
        for (; m < static_cast<size_t>(n2); ++m) {
            const double rdiff = invr1 - invr2[m];
            const double d1 = c1 * rdiff;
            const double d12 = c1 * deriv2[m];
            const double d2 = (c * (-rdiff)) * deriv2[m];
            if (d1_row != nullptr) d1_row[m] += d1;
            if (d1pt_row != nullptr) d1pt_row[m] -= d1;
            if (d12_row != nullptr) d12_row[m] += d12;
            if (d12pt_row != nullptr) d12pt_row[m] -= d12;
            if (d2_row != nullptr) d2_row[m] += d2;
            if (d2pt_row != nullptr) d2pt_row[m] -= d2;
        }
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
HWY_EXPORT(AccumulateGradientBlocksBatched);
HWY_EXPORT(AccumulateGradientBlocksBatchedPairtype);
HWY_EXPORT(RecipSqrtCube);

void recip_sqrt_cube(double* HWY_RESTRICT invr, double* HWY_RESTRICT deriv,
                     const double* HWY_RESTRICT r2,
                     const double* HWY_RESTRICT num, int64_t count)
{
    HWY_DYNAMIC_DISPATCH(RecipSqrtCube)(invr, deriv, r2, num, count);
}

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

void accumulate_gradient_blocks_batched(
    double* HWY_RESTRICT d1_data, double* HWY_RESTRICT d2_data,
    double* HWY_RESTRICT d12_data, int64_t d_cols, int64_t n1,
    const double* HWY_RESTRICT invr1_arr,
    const double* HWY_RESTRICT deriv_x1_arr, const double* HWY_RESTRICT invr2,
    const double* HWY_RESTRICT deriv2, double c, int64_t n2)
{
    HWY_DYNAMIC_DISPATCH(AccumulateGradientBlocksBatched)
    (d1_data, d2_data, d12_data, d_cols, n1, invr1_arr, deriv_x1_arr, invr2,
     deriv2, c, n2);
}

void accumulate_gradient_blocks_batched_pairtype(
    double* HWY_RESTRICT d1_data, double* HWY_RESTRICT d2_data,
    double* HWY_RESTRICT d12_data, double* HWY_RESTRICT d1pt_data,
    double* HWY_RESTRICT d2pt_data, double* HWY_RESTRICT d12pt_data,
    int64_t d_cols, int64_t n1, const double* HWY_RESTRICT invr1_arr,
    const double* HWY_RESTRICT deriv_x1_arr, const double* HWY_RESTRICT invr2,
    const double* HWY_RESTRICT deriv2, double c, int64_t n2)
{
    HWY_DYNAMIC_DISPATCH(AccumulateGradientBlocksBatchedPairtype)
    (d1_data, d2_data, d12_data, d1pt_data, d2pt_data, d12pt_data, d_cols, n1,
     invr1_arr, deriv_x1_arr, invr2, deriv2, c, n2);
}

}  // namespace hwy_kernels
}  // namespace gpr
#endif  // HWY_ONCE

#endif  // USE_HIGHWAY
