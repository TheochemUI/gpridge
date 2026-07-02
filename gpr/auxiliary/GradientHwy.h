// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

// Highway SIMD-accelerated inner kernel for
// Gradient::calculateGradientBetweenMovingAtoms().
//
// Vectorizes the innermost (fixed n, over m) accumulation that dominates the
// gradient-enhanced covariance assembly (the compute-bound hot path):
//   r_diff      = invr1 - invr2[m]
//   D1row[m]   += c1 * r_diff
//   D12row[m]  += c1 * deriv2[m]
//   D2row[m]   += (c * (-r_diff)) * deriv2[m]
// with c = -4 * lengtScale2_rec and c1 = c * deriv_x1. Pairtype fields store
// the negative of the same contribution in the active pairtype block.

#ifndef GPR_AUXILIARY_GRADIENT_HWY_H_
#define GPR_AUXILIARY_GRADIENT_HWY_H_

#ifdef USE_HIGHWAY

#include <hwy/highway.h>

#include <cstdint>

namespace gpr {
namespace hwy_kernels {

// Accumulate the D1/D2/D12 contributions for one x1 row (fixed n) across all
// m in [0, count). Pointers are the contiguous (RowMajor) row starts.
HWY_ATTR void accumulate_gradient_blocks(double* HWY_RESTRICT d1_row,
                                         double* HWY_RESTRICT d2_row,
                                         double* HWY_RESTRICT d12_row,
                                         const double* HWY_RESTRICT invr2,
                                         const double* HWY_RESTRICT deriv2,
                                         double c, double deriv_x1,
                                         double invr1, int64_t count);

// Batched: the whole n1 x n2 block in one call (d*_data = block bases, row
// stride d_cols; invr1_arr/deriv_x1_arr = per-row precomputes) so the per-row
// cross-TU dispatch/call overhead is amortized. Identical arithmetic to the
// per-row variant.
HWY_ATTR void accumulate_gradient_blocks_batched(
    double* HWY_RESTRICT d1_data, double* HWY_RESTRICT d2_data,
    double* HWY_RESTRICT d12_data, int64_t d_cols, int64_t n1,
    const double* HWY_RESTRICT invr1_arr,
    const double* HWY_RESTRICT deriv_x1_arr, const double* HWY_RESTRICT invr2,
    const double* HWY_RESTRICT deriv2, double c, int64_t n2);

// Batched aggregate + pairtype variant. Each non-null aggregate pointer gets
// D += deriv, and each non-null pairtype pointer gets D_pt -= deriv over the
// same n1 x n2 block and row stride.
HWY_ATTR void accumulate_gradient_blocks_batched_pairtype(
    double* HWY_RESTRICT d1_data, double* HWY_RESTRICT d2_data,
    double* HWY_RESTRICT d12_data, double* HWY_RESTRICT d1pt_data,
    double* HWY_RESTRICT d2pt_data, double* HWY_RESTRICT d12pt_data,
    int64_t d_cols, int64_t n1, const double* HWY_RESTRICT invr1_arr,
    const double* HWY_RESTRICT deriv_x1_arr, const double* HWY_RESTRICT invr2,
    const double* HWY_RESTRICT deriv2, double c, int64_t n2);

// Vectorized inverse-distance precompute over a contiguous batch:
//   invr[i]  = 1 / sqrt(r2[i])
//   deriv[i] = num[i] * invr[i]^3
// The expensive sqrt/reciprocal is done SIMD-wide; bit-identical to the scalar
// 1.0/std::sqrt + cube (hardware vsqrtpd rounds like std::sqrt).
HWY_ATTR void recip_sqrt_cube(double* HWY_RESTRICT invr,
                              double* HWY_RESTRICT deriv,
                              const double* HWY_RESTRICT r2,
                              const double* HWY_RESTRICT num, int64_t count);

}  // namespace hwy_kernels
}  // namespace gpr

#endif  // USE_HIGHWAY
#endif  // GPR_AUXILIARY_GRADIENT_HWY_H_
