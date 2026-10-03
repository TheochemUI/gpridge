// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "CutoffNeighbors.h"

#include <vesin.h>

#include <cmath>
#include <stdexcept>
#include <string>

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

    struct NeighborStorage {
        VesinNeighborList list;
        ~NeighborStorage()
        {
            vesin_free(&list);
        }
    } storage;
    VesinOptions options{};
    options.cutoff = cutoff;
    options.full = false;
    options.sorted = true;
    options.algorithm = VesinCellList;
    options.skin = 0.0;
    options.n_threads = 1;
    options.return_shifts = true;
    const char* error = nullptr;
    const int status = vesin_neighbors(
        reinterpret_cast<const double(*)[3]>(positions), count,
        reinterpret_cast<const double(*)[3]>(cell.data()), periodic.data(),
        VesinDevice{VesinCPU, 0}, options, &storage.list, &error);
    if (status != 0)
        throw std::runtime_error(error
                                     ? std::string(error)
                                     : "Vesin cutoff-list construction failed");

    std::vector<CutoffPair> pairs;
    pairs.reserve(storage.list.length);
    for (std::size_t i = 0; i < storage.list.length; ++i) {
        pairs.push_back({storage.list.pairs[i][0],
                         storage.list.pairs[i][1],
                         {storage.list.shifts[i][0], storage.list.shifts[i][1],
                          storage.list.shifts[i][2]}});
    }
    return pairs;
}

}  // namespace gpr::geometry
