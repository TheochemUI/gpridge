// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#pragma once

#include <rgdesc.h>

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "MinImage.h"

namespace aux::detail {

/// @brief Borrow a flat xyz array for an rgdesc fit or assignment.
inline rgdesc_align_cloud_t alignmentCloud(
    const Eigen::VectorXd& positions, const std::uint32_t* species = nullptr,
    const double* cell = nullptr)
{
    rgdesc_align_cloud_t points{};
    points.version = RGDESC_VERSION_INIT;
    points.n_atoms = static_cast<std::size_t>(positions.size() / 3);
    points.positions = positions.data();
    points.species = species;
    points.cell = cell;
    if (cell) {
        const auto axes = gpr::geometry::cellPeriodicAxes(cell);
        std::copy(axes.begin(), axes.end(), points.periodic);
    }
    return points;
}

}  // namespace aux::detail
