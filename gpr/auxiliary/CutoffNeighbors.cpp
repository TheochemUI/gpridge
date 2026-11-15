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

    // An open boundary has no images. The band contact check asks for this
    // list on every trial step of every image, each time at a new geometry.
    // Padding that geometry into a periodic link-cell box and rebuilding
    // the partner stencil is the host-time clock (0.30 ms a list, against
    // a few dozen FLOPs of Cartesian pairs). The rows are the half list
    // linkcell returns for half=1 and closed=0: i < j, zero shift, and a
    // squared distance strictly below cutoff^2.
    if (!periodic[0] && !periodic[1] && !periodic[2]) {
        const double limit = cutoff * cutoff;
        std::vector<CutoffPair> pairs;
        pairs.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            const double xi = positions[3 * i];
            const double yi = positions[3 * i + 1];
            const double zi = positions[3 * i + 2];
            for (std::size_t j = i + 1; j < count; ++j) {
                const double dx = positions[3 * j] - xi;
                const double dy = positions[3 * j + 1] - yi;
                const double dz = positions[3 * j + 2] - zi;
                if (dx * dx + dy * dy + dz * dz < limit)
                    pairs.push_back({i, j, {0, 0, 0}});
            }
        }
        return pairs;
    }

    lc_cell raw{};
    raw.ax = cell[0];
    raw.ay = cell[1];
    raw.az = cell[2];
    raw.bx = cell[3];
    raw.by = cell[4];
    raw.bz = cell[5];
    raw.cx = cell[6];
    raw.cy = cell[7];
    raw.cz = cell[8];
    const int pbc[3] = {periodic[0] ? 1 : 0, periodic[1] ? 1 : 0,
                        periodic[2] ? 1 : 0};
    std::size_t n_pairs = 0;
    if (lc_pairs_within_pbc(positions, count, &raw, pbc, cutoff, nullptr, 0.0,
                            1, 0, 0, nullptr, 0, &n_pairs) != 0) {
        const char* error = lc_last_error();
        throw std::runtime_error(error ? error : "linkcell cutoff list failed");
    }
    std::vector<lc_pair> neighbors(n_pairs);
    if (n_pairs > 0 &&
        lc_pairs_within_pbc(positions, count, &raw, pbc, cutoff, nullptr, 0.0,
                            1, 0, 0, neighbors.data(), n_pairs,
                            &n_pairs) != 0) {
        const char* error = lc_last_error();
        throw std::runtime_error(error ? error : "linkcell cutoff list failed");
    }
    neighbors.resize(n_pairs);
    std::vector<CutoffPair> pairs;
    pairs.reserve(neighbors.size());
    for (const auto& pair: neighbors)
        pairs.push_back({static_cast<std::size_t>(pair.i),
                         static_cast<std::size_t>(pair.j),
                         {pair.shift[0], pair.shift[1], pair.shift[2]}});
    std::sort(pairs.begin(), pairs.end(), [](const auto& a, const auto& b) {
        return std::tie(a.first, a.second, a.shift) <
               std::tie(b.first, b.second, b.shift);
    });
    return pairs;
}

}  // namespace gpr::geometry
