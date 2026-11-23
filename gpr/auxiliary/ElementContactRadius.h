// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <array>
#include <cstddef>

namespace gpr::geometry {

/// Cordero single-bond covalent radius in Angstrom. Unknown heavy elements
/// retain the historical 1.50 Angstrom fallback.
[[nodiscard]] inline double covalentContactRadius(int atomic_number) noexcept
{
    static constexpr std::array<double, 37> radius = {
        0.0,  0.31, 0.28, 1.28, 0.96, 0.84, 0.76, 0.71, 0.66, 0.57,
        0.58, 1.66, 1.41, 1.21, 1.11, 1.07, 1.05, 1.02, 1.06, 2.03,
        1.76, 1.70, 1.60, 1.53, 1.39, 1.39, 1.32, 1.26, 1.24, 1.32,
        1.22, 1.22, 1.20, 1.19, 1.20, 1.20, 1.16};
    return atomic_number > 0 && atomic_number < static_cast<int>(radius.size())
               ? radius[static_cast<std::size_t>(atomic_number)]
               : 1.50;
}

/// Historical ZBL-domain contact onset: 0.75 of the covalent-radii sum.
[[nodiscard]] inline double elementContactFloorRadius(int first,
                                                      int second) noexcept
{
    if (first <= 0 || second <= 0) return 0.0;
    return 0.75 *
           (covalentContactRadius(first) + covalentContactRadius(second));
}

}  // namespace gpr::geometry
