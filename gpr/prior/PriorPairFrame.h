// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// The atoms a pair prior mean sees. A band carries the moving atoms of its
// frame only, so a pair prior evaluates the moving atoms against each other
// and against the fixed atoms, which stay where the frame put them. Pair
// vectors follow the minimum image of the cell, so a bond across a periodic
// boundary is the bond it is and not the long way round.

#ifndef GPR_PRIOR_PRIOR_PAIR_FRAME_H_
#define GPR_PRIOR_PRIOR_PAIR_FRAME_H_

#include <Eigen/Core>
#include <cstddef>
#include <vector>

#include "../../structures/Structures.h"
#include "../auxiliary/MinImage.h"

namespace gpr {
namespace priors {

struct PriorPairFrame {
    /// Atomic numbers of the atoms the band moves, in band order.
    std::vector<int> moving_numbers;
    /// Fixed atoms: Cartesian positions and atomic numbers.
    std::vector<Eigen::Vector3d> fixed_positions;
    std::vector<int> fixed_numbers;
    geometry::PairBox box;

    PriorPairFrame() = default;

    /// Moving and fixed atoms from the frame's flags. A configuration
    /// without full-frame positions or flags is a band of every atom.
    explicit PriorPairFrame(const AtomsConfiguration& config) : box(config.cell)
    {
        const Eigen::Index n = config.atomicNrs.size();
        const bool flagged =
            config.is_frozen.size() == n && config.positions.size() == 3 * n;
        for (Eigen::Index i = 0; i < n; ++i) {
            const int z = static_cast<int>(*(config.atomicNrs.data() + i));
            if (!flagged || *(config.is_frozen.data() + i) == MOVING_ATOM) {
                moving_numbers.push_back(z);
                continue;
            }
            fixed_positions.emplace_back(
                *(config.positions.data() + 3 * i),
                *(config.positions.data() + 3 * i + 1),
                *(config.positions.data() + 3 * i + 2));
            fixed_numbers.push_back(z);
        }
    }

    [[nodiscard]] Eigen::Index coordinates() const noexcept
    {
        return 3 * static_cast<Eigen::Index>(moving_numbers.size());
    }

    /// True when some pair of atoms with known elements involves a moving
    /// atom.
    [[nodiscard]] bool hasPair() const noexcept
    {
        std::size_t known = 0;
        for (int z: moving_numbers)
            known += z > 0;
        if (known == 0) return false;
        if (known > 1) return true;
        for (int z: fixed_numbers)
            if (z > 0) return true;
        return false;
    }

    /// Calls visit(i, j, Zi, Zj, d) for every moving-moving pair i < j and
    /// every moving-fixed pair, where d = x_i - x_j under the minimum image.
    /// A fixed partner has j == -1: it carries no coordinates.
    template <typename Positions, typename Visit>
    void forEachPair(const Positions& positions, Visit&& visit) const
    {
        const std::size_t n = moving_numbers.size();
        for (std::size_t i = 0; i < n; ++i) {
            const int Zi = moving_numbers[i];
            if (Zi <= 0) continue;
            const Eigen::Index ix = static_cast<Eigen::Index>(3 * i);
            const Eigen::Vector3d xi(positions(ix), positions(ix + 1),
                                     positions(ix + 2));
            for (std::size_t j = i + 1; j < n; ++j) {
                const int Zj = moving_numbers[j];
                if (Zj <= 0) continue;
                const Eigen::Index jx = static_cast<Eigen::Index>(3 * j);
                const Eigen::Vector3d xj(positions(jx), positions(jx + 1),
                                         positions(jx + 2));
                visit(ix, jx, Zi, Zj,
                      Eigen::Vector3d(box.displacement(xj, xi)));
            }
            for (std::size_t k = 0; k < fixed_numbers.size(); ++k) {
                const int Zk = fixed_numbers[k];
                if (Zk <= 0) continue;
                visit(
                    ix, Eigen::Index{-1}, Zi, Zk,
                    Eigen::Vector3d(box.displacement(fixed_positions[k], xi)));
            }
        }
    }
};

}  // namespace priors
}  // namespace gpr

#endif  // GPR_PRIOR_PRIOR_PAIR_FRAME_H_
