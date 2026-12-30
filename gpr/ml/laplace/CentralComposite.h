// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <Eigen/Core>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gpr::laplace::detail {

struct CentralCompositeDesign {
    double radius;
    int corners;
};

// Each column of scale is an independent direction. Tied parameters add
// rows, so counting the rows would generate spurious particles.
inline CentralCompositeDesign mapCentralComposite(
    const Eigen::VectorXd& mode, const Eigen::MatrixXd& scale, double radius,
    bool include_corners, std::vector<Eigen::VectorXd>& points)
{
    const auto q = scale.cols();
    const bool full = include_corners && q > 1;
    using Limits = std::numeric_limits<int>;
    if (full && q >= Limits::digits) {
        throw std::invalid_argument("CCD corner count is not representable");
    }
    const int corners = full ? (1 << q) : 0;
    if (q <= 0 || q > (Limits::max() - 1 - corners) / 2) {
        throw std::invalid_argument("CCD point count is not representable");
    }
    if (radius <= 0.0) radius = std::sqrt(static_cast<double>(q) + 2.0);

    points.clear();
    points.reserve(1 + 2 * q + corners);
    // Reuse the standardised coordinate. Only the mapped points survive.
    Eigen::VectorXd z = Eigen::VectorXd::Zero(q);
    const auto append = [&] { points.emplace_back(mode + scale * z); };
    append();
    for (int i = 0; i < q; ++i) {
        z(i) = radius;
        append();
        z(i) = -radius;
        append();
        z(i) = 0.0;
    }
    // In one dimension the two axial points already cover the corners.
    if (full) {
        const double a = radius / std::sqrt(static_cast<double>(q));
        for (int mask = 0; mask < corners; ++mask) {
            for (int i = 0; i < q; ++i) {
                z(i) = ((mask >> i) & 1) ? a : -a;
            }
            append();
        }
    }
    return {radius, corners};
}

}  // namespace gpr::laplace::detail
