// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_AUXILIARY_CUTOFFNEIGHBORS_H_
#define GPR_AUXILIARY_CUTOFFNEIGHBORS_H_

#include <array>
#include <cstddef>
#include <vector>

namespace gpr::geometry {

struct CutoffPair {
    std::size_t first;
    std::size_t second;
    std::array<int, 3> shift;
};

/// Half list of periodic image pairs. Displacements belong to the caller's
/// geometry convention; this function only supplies topology and image labels.
/// Each call owns its allocation. Periodic lists use linkcell; an open axis
/// uses Vesin. The command-line searches default to one neighbour thread
/// per rank; RAYON_NUM_THREADS controls linkcell's pool.
std::vector<CutoffPair> cutoffNeighbors(const double* positions,
                                        std::size_t count,
                                        const std::array<double, 9>& cell,
                                        const std::array<bool, 3>& periodic,
                                        double cutoff);

}  // namespace gpr::geometry

#endif  // GPR_AUXILIARY_CUTOFFNEIGHBORS_H_
