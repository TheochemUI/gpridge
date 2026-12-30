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
        return open
                   ? linkcell::pairs_open(positions, count, cutoff, hint)
                   : linkcell::pairs_within_pbc(positions, count, box, periodic,
                                                cutoff, nullptr, hint, true);
    };
    // Size the initial bin edge so sparse vacuum cells neither throw
    // "too fine" nor allocate multi-million-bin meshes for small molecules.
    // The bin hint only governs cell partitioning; the returned pairs and
    // their sorted order remain identical.
    double hint = 0.0;
    if (!open) {
        const double ax = cell[0], ay = cell[1], az = cell[2];
        const double bx = cell[3], by = cell[4], bz = cell[5];
        const double cx = cell[6], cy = cell[7], cz = cell[8];
        const double lengths[3] = {std::hypot(ax, ay, az),
                                   std::hypot(bx, by, bz),
                                   std::hypot(cx, cy, cz)};
        const double longest =
            std::max({lengths[0], lengths[1], lengths[2], cutoff});
        if (count <= 64) {
            hint = longest;
        } else {
            const double bcx = by * cz - bz * cy;
            const double bcy = bz * cx - bx * cz;
            const double bcz = bx * cy - by * cx;
            const double cax = cy * az - cz * ay;
            const double cay = cz * ax - cx * az;
            const double caz = cx * ay - cy * ax;
            const double abx = ay * bz - az * by;
            const double aby = az * bx - ax * bz;
            const double abz = ax * by - ay * bx;
            const double vol = std::abs(ax * bcx + ay * bcy + az * bcz);
            const double nbc = std::hypot(bcx, bcy, bcz);
            const double nca = std::hypot(cax, cay, caz);
            const double nab = std::hypot(abx, aby, abz);
            if (vol > 0.0 && nbc > 0.0 && nca > 0.0 && nab > 0.0) {
                const double widths[3] = {vol / nbc, vol / nca, vol / nab};
                const double max_total_bins =
                    std::min(8.0 * static_cast<double>(count), 1048576.0);
                constexpr double kMaxAxisBins = 500000.0;
                double edge = cutoff;
                while (edge < longest) {
                    const double n0 =
                        std::max(1.0, std::floor(widths[0] / edge));
                    const double n1 =
                        std::max(1.0, std::floor(widths[1] / edge));
                    const double n2 =
                        std::max(1.0, std::floor(widths[2] / edge));
                    if (n0 <= kMaxAxisBins && n1 <= kMaxAxisBins &&
                        n2 <= kMaxAxisBins &&
                        n0 * n1 * n2 <= max_total_bins) {
                        break;
                    }
                    edge = std::min(edge * 2.0, longest);
                }
                if (edge > cutoff) hint = edge;
            }
        }
    } else if (count <= 64) {
        double max_span = cutoff;
        for (int axis = 0; axis < 3; ++axis) {
            double lo = positions[axis], hi = lo;
            for (std::size_t i = 1; i < count; ++i) {
                const double value = positions[3 * i + axis];
                lo = std::min(lo, value);
                hi = std::max(hi, value);
            }
            max_span = std::max(max_span, hi - lo);
        }
        if (max_span > cutoff) hint = max_span;
    }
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
