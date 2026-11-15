// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "CutoffNeighbors.h"

#include <algorithm>
#include <cmath>
#include <linkcell.hpp>
#include <stdexcept>
#include <string>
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
    const linkcell::Cell box = linkcell::Cell::from_vectors(
        {cell[0], cell[1], cell[2]}, {cell[3], cell[4], cell[5]},
        {cell[6], cell[7], cell[8]});
    // half keeps one side of (i, j, S) and (j, i, -S). An open cell has
    // no lattice, so pairs_open is that half list on the occupied bins.
    // A mask stays on pairs_within_pbc. A non-positive hint is the
    // library default. A cutoff much smaller than the box asks for a
    // mesh the library refuses; doubling the edge keeps the same pairs
    // and stops once one bin covers the longest axis.
    const auto query = [&](double hint) {
        return open ? linkcell::pairs_open(positions, count, cutoff, hint)
                    : linkcell::pairs_within_pbc(positions, count, box,
                                                 periodic, cutoff, nullptr,
                                                 hint, true);
    };
    double hint = 0.0;
    std::vector<linkcell::ShiftedPair> neighbors;
    for (;;) {
        try {
            neighbors = query(hint);
            break;
        } catch (const linkcell::Error& error) {
            const std::string message = error.what();
            if (message.find("too fine") == std::string::npos) throw;
            const double edge = hint > 0.0 ? hint : cutoff;
            double longest = edge;
            if (open) {
                for (int axis = 0; axis < 3; ++axis) {
                    double lo = positions[axis], hi = lo;
                    for (std::size_t i = 1; i < count; ++i) {
                        const double value = positions[3 * i + axis];
                        lo = std::min(lo, value);
                        hi = std::max(hi, value);
                    }
                    longest = std::max(longest, hi - lo);
                }
            } else {
                const double lengths[3] = {
                    std::hypot(cell[0], cell[1], cell[2]),
                    std::hypot(cell[3], cell[4], cell[5]),
                    std::hypot(cell[6], cell[7], cell[8])};
                for (const double length: lengths)
                    if (length > 0.0) longest = std::max(longest, length);
            }
            const double next = std::min(edge * 2.0, std::max(edge, longest));
            if (!(next > edge) || !std::isfinite(next)) throw;
            hint = next;
        }
    }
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
