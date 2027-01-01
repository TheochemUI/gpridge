// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <Eigen/Core>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <vector>

#include "../RgminAbi.h"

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
    if (scale.rows() != mode.size() || scale.cols() == 0) {
        throw std::invalid_argument(
            "CCD scale must map directions into the mode");
    }
    ::gpr::rgmin_abi::requireCompatibleLibrary();
    const auto q = static_cast<std::size_t>(scale.cols());
    std::size_t count = 0, corners = 0;
    double resolved = 0.0;
    if (rgmin_ccd_layout(q, radius, include_corners, &count, &corners,
                         &resolved) != RGMIN_SUCCESS ||
        count > static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::invalid_argument("Invalid CCD radius or point count");
    }

    points.clear();
    points.reserve(count);
    Eigen::VectorXd z(scale.cols());
    for (std::size_t i = 0; i < count; ++i) {
        if (rgmin_ccd_point(q, resolved, include_corners, i, z.data(), q) !=
            RGMIN_SUCCESS) {
            throw std::runtime_error(
                "rgmin rejected a point in its CCD layout");
        }
        points.emplace_back(mode + scale * z);
    }
    return {resolved, static_cast<int>(corners)};
}

}  // namespace gpr::laplace::detail
