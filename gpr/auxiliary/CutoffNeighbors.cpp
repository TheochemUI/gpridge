// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "CutoffNeighbors.h"

#include <algorithm>
#include <cmath>
#include <linkcell.hpp>
#include <stdexcept>
#include <tuple>

namespace gpr::geometry {

std::vector<CutoffPair> cutoffNeighbors(const double* positions,
                                        std::size_t count,
                                        const std::array<double, 9>& cell,
                                        const std::array<bool, 3>& periodic,
                                        double cutoff)
{
    if (!(cutoff > 0.0) || !std::isfinite(cutoff))
        throw std::invalid_argument(
            "neighbor cutoff must be finite and positive");
    if (count == 0) return {};
    if (!positions)
        throw std::invalid_argument("neighbor positions are required");

    const bool open = !periodic[0] && !periodic[1] && !periodic[2];
    // half keeps one side of (i, j, S) and (j, i, -S). An open cell has
    // no lattice, so pairs_open is that half list on the occupied bins.
    // A mask stays on pairs_within_pbc, which bins each open axis the
    // same way and does not pad it into a periodic box.
    const std::vector<linkcell::ShiftedPair> neighbors =
        open ? linkcell::pairs_open(positions, count, cutoff)
             : linkcell::pairs_within_pbc(
                   positions, count,
                   linkcell::Cell::from_vectors({cell[0], cell[1], cell[2]},
                                                {cell[3], cell[4], cell[5]},
                                                {cell[6], cell[7], cell[8]}),
                   periodic, cutoff, nullptr, 0.0, true);
    std::vector<CutoffPair> pairs;
    pairs.reserve(neighbors.size());
    for (const auto& pair: neighbors)
        pairs.push_back({static_cast<std::size_t>(pair.i),
                         static_cast<std::size_t>(pair.j), pair.shift});
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        return std::tie(a.first, a.second, a.shift) <
               std::tie(b.first, b.second, b.shift);
    });
    return pairs;
}

}  // namespace gpr::geometry
