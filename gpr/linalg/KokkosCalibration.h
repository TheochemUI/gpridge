// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

// Unit-calibration shortcuts shared with the host posterior
// (looCalibrationIsUnityFromCholeskyDiagonal and
// precisionBoundsCertifyUnitCalibration). The block test is inconclusive
// at order 128 or below, matching blockPrecisionLowerBounds.

#include <Kokkos_Core.hpp>

namespace gpr::linalg {

inline constexpr int kokkos_calibration_block = 64;
inline constexpr double kokkos_chi_square_median = 0.4549364231195727;

KOKKOS_INLINE_FUNCTION double kokkos_calibration_limit()
{
    return Kokkos::sqrt(kokkos_chi_square_median) *
           (1.0 - 128.0 * 2.2204460492503131e-16);
}

KOKKOS_INLINE_FUNCTION double kokkos_nudge_down(double value)
{
    return Kokkos::nextafter(value, -Kokkos::Experimental::infinity_v<double>);
}

KOKKOS_INLINE_FUNCTION double kokkos_nudge_up(double value)
{
    return Kokkos::nextafter(value, Kokkos::Experimental::infinity_v<double>);
}

/// Column-major factor. |alpha_i| L_ii bounds each leave-one-out score.
KOKKOS_INLINE_FUNCTION bool kokkos_diagonal_certifies(const double* factor,
                                                      int stride,
                                                      const double* alpha,
                                                      int n)
{
    if (n < 2) return true;
    const double limit = kokkos_calibration_limit();
    int below = 0;
    for (int i = 0; i < n; ++i) {
        const double weight = alpha[i];
        const double entry = factor[i + static_cast<int>(stride) * i];
        if (!Kokkos::isfinite(weight) || !Kokkos::isfinite(entry) ||
            !(entry > 0.0))
            return false;
        if (Kokkos::abs(weight) * entry < limit) ++below;
    }
    return below > n / 2;
}

/// Columns of one diagonal block whose outward-rounded inverse-column
/// bound certifies the score. An inconclusive block contributes nothing.
KOKKOS_INLINE_FUNCTION int kokkos_block_columns_below(const double* factor,
                                                      int stride,
                                                      const double* alpha,
                                                      int start, int count)
{
    double inverse_lo[kokkos_calibration_block];
    double inverse_hi[kokkos_calibration_block];
    const double limit = kokkos_calibration_limit();
    int below = 0;
    for (int column = 0; column < count; ++column) {
        double bound = 0.0;
        bool finite = true;
        for (int row = column; row < count; ++row) {
            double sum_lo = 0.0, sum_hi = 0.0;
            for (int k = column; k < row; ++k) {
                const double coefficient =
                    factor[(start + row) + stride * (start + k)];
                const double product_lo =
                    coefficient *
                    (coefficient >= 0.0 ? inverse_lo[k] : inverse_hi[k]);
                const double product_hi =
                    coefficient *
                    (coefficient >= 0.0 ? inverse_hi[k] : inverse_lo[k]);
                sum_lo =
                    kokkos_nudge_down(sum_lo + kokkos_nudge_down(product_lo));
                sum_hi = kokkos_nudge_up(sum_hi + kokkos_nudge_up(product_hi));
            }
            const double rhs = row == column ? 1.0 : 0.0;
            const double diag = factor[(start + row) + stride * (start + row)];
            if (!(diag > 0.0) || !Kokkos::isfinite(diag)) {
                finite = false;
                break;
            }
            inverse_lo[row] =
                kokkos_nudge_down(kokkos_nudge_down(rhs - sum_hi) / diag);
            inverse_hi[row] =
                kokkos_nudge_up(kokkos_nudge_up(rhs - sum_lo) / diag);
            if (!Kokkos::isfinite(inverse_lo[row]) ||
                !Kokkos::isfinite(inverse_hi[row])) {
                finite = false;
                break;
            }
            const double minimum = inverse_lo[row] > 0.0   ? inverse_lo[row]
                                   : inverse_hi[row] < 0.0 ? -inverse_hi[row]
                                                           : 0.0;
            const double square =
                Kokkos::max(0.0, kokkos_nudge_down(minimum * minimum));
            bound = Kokkos::max(0.0, kokkos_nudge_down(bound + square));
        }
        if (!finite || !(bound > 0.0) ||
            !Kokkos::isfinite(alpha[start + column]))
            continue;
        if (Kokkos::abs(alpha[start + column]) / Kokkos::sqrt(bound) < limit)
            ++below;
    }
    return below;
}

KOKKOS_INLINE_FUNCTION bool kokkos_block_precision_certifies(
    const double* factor, int stride, const double* alpha, int n)
{
    if (n <= 2 * kokkos_calibration_block) return false;
    int below = 0;
    for (int start = 0; start < n; start += kokkos_calibration_block) {
        const int count = Kokkos::min(kokkos_calibration_block, n - start);
        below +=
            kokkos_block_columns_below(factor, stride, alpha, start, count);
    }
    return below > n / 2;
}

}  // namespace gpr::linalg
