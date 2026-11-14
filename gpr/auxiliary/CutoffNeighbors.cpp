// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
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
