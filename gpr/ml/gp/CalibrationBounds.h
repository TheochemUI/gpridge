// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Háskóli Íslands
// See LICENSE for details.
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>

namespace gpr::detail {

/// Lower bounds on column norms of a triangular inverse. Outward rounding
/// encloses each forward substitution; the closest endpoint to zero bounds
/// each squared component from below. Empty output means inconclusive.
inline Eigen::VectorXd triangularPrecisionLowerBounds(
    const Eigen::Ref<const Eigen::MatrixXd>& lower)
{
    const Eigen::Index order = lower.rows();
    if (order == 0 || lower.cols() != order || !lower.allFinite() ||
        (lower.diagonal().array() <= 0.0).any())
        return {};
    // Outward rounding requires gradual underflow. A process that flushes
    // subnormal arithmetic uses the full precision calculation instead.
    volatile double normal_min = std::numeric_limits<double>::min();
    volatile double half_min = normal_min * 0.5;
    if (!(half_min > 0.0)) return {};
    const double infinity = std::numeric_limits<double>::infinity();
    const auto down = [&](double value) {
        return std::nextafter(value, -infinity);
    };
    const auto up = [&](double value) {
        return std::nextafter(value, infinity);
    };
    Eigen::VectorXd bounds = Eigen::VectorXd::Zero(order);
    Eigen::VectorXd lo(order), hi(order);
    for (Eigen::Index column = 0; column < order; ++column) {
        for (Eigen::Index row = column; row < order; ++row) {
            double sum_lo = 0.0, sum_hi = 0.0;
            for (Eigen::Index k = column; k < row; ++k) {
                const double coefficient = lower(row, k);
                const double product_lo =
                    coefficient * (coefficient >= 0.0 ? lo(k) : hi(k));
                const double product_hi =
                    coefficient * (coefficient >= 0.0 ? hi(k) : lo(k));
                sum_lo = down(sum_lo + down(product_lo));
                sum_hi = up(sum_hi + up(product_hi));
            }
            const double rhs = row == column ? 1.0 : 0.0;
            lo(row) = down(down(rhs - sum_hi) / lower(row, row));
            hi(row) = up(up(rhs - sum_lo) / lower(row, row));
            if (!std::isfinite(lo(row)) || !std::isfinite(hi(row))) return {};
            const double minimum = lo(row) > 0.0   ? lo(row)
                                   : hi(row) < 0.0 ? -hi(row)
                                                   : 0.0;
            const double square = std::max(0.0, down(minimum * minimum));
            bounds(column) = std::max(0.0, down(bounds(column) + square));
        }
    }
    return bounds.allFinite() ? bounds : Eigen::VectorXd{};
}

/// A strict majority of upper score bounds below the population median
/// certifies unit calibration, including both middle scores for even order.
inline bool precisionBoundsCertifyUnitCalibration(const Eigen::VectorXd& alpha,
                                                  const Eigen::VectorXd& bounds)
{
    if (alpha.size() < 2 || alpha.size() != bounds.size() ||
        !alpha.allFinite() || !bounds.allFinite())
        return false;
    const double limit = std::sqrt(0.4549364231195727) *
                         (1.0 - 128.0 * std::numeric_limits<double>::epsilon());
    Eigen::Index below = 0;
    for (Eigen::Index i = 0; i < alpha.size(); ++i) {
        if (bounds(i) > 0.0 &&
            std::abs(alpha(i)) / std::sqrt(bounds(i)) < limit)
            ++below;
    }
    return below > alpha.size() / 2;
}

}  // namespace gpr::detail
