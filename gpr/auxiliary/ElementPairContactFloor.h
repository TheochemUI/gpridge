// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

#include "../prior/ZBLPriorMean.h"
#include "PairDistanceDomain.h"

namespace gpr::geometry {

/// Contact floor of a molecular domain, one distance per atom pair.
///
/// The scalar floor is the legacy endpoint bound (r_limit times the
/// shortest pair in the endpoints or the seed). It is one number for every
/// pair, so a reaction that forms H2 (0.74 A) leaves every heavy-atom pair
/// free down to 0.3 A: on H2CO, HCN+H2 and the formamide cation the band
/// relaxed C-O and C-N to 0.54-0.67 A, the oracle answered with 100-130
/// eV/A, and the amplitude fit never recovered. With atomic numbers the
/// floor of a pair is at least the radius at which the ZBL prior mean's
/// repulsion switches on (0.75 of the Cordero covalent sum): the shortest
/// distance real bonding reaches, and the edge of the domain in which the
/// residual process is the whole model.
class ElementPairContactFloor {
public:
    ElementPairContactFloor() = default;
    ElementPairContactFloor(double scalar_floor,
                            std::vector<int> atomic_numbers)
        : scalar_(scalar_floor > 0.0 ? scalar_floor : 0.0),
          atomic_numbers_(std::move(atomic_numbers))
    {
        for (std::size_t i = 0; i < atomic_numbers_.size(); ++i)
            for (std::size_t j = i + 1; j < atomic_numbers_.size(); ++j)
                cutoff_ = std::max(cutoff_, floor(i, j));
        cutoff_ = std::max(cutoff_, scalar_);
    }

    [[nodiscard]] bool active() const noexcept
    {
        return cutoff_ > 0.0;
    }

    /// The legacy scalar bound (0 when disabled).
    [[nodiscard]] double scalar() const noexcept
    {
        return scalar_;
    }

    /// The largest pair floor: no pair beyond it can violate the domain.
    [[nodiscard]] double cutoff() const noexcept
    {
        return cutoff_;
    }

    [[nodiscard]] std::size_t atomCount() const noexcept
    {
        return atomic_numbers_.size();
    }

    /// Floor of the pair (i, j); the scalar bound when a Z is unknown.
    [[nodiscard]] double floor(std::size_t i, std::size_t j) const noexcept
    {
        double bound = scalar_;
        if (i < atomic_numbers_.size() && j < atomic_numbers_.size()) {
            bound =
                std::max(bound, priors::ZBLPriorMean::repulsionOnsetRadius(
                                    atomic_numbers_[i], atomic_numbers_[j]));
        }
        return bound;
    }

    /// Smallest ratio of a pair distance to its floor over the moving pairs,
    /// capped at one. Below one the geometry is outside the domain; the
    /// ratio is the metric limitPairDistanceStep bisects against a floor of
    /// one. Frozen-frozen pairs (indices at or beyond moving_count) do not
    /// constrain the moving coordinates.
    [[nodiscard]] double minimumRatio(const Eigen::VectorXd& positions,
                                      const std::array<double, 9>& cell,
                                      Eigen::Index moving_count = -1) const
    {
        if (!active()) return 1.0;
        if (positions.size() % 3 != 0 || !positions.allFinite()) return 0.0;
        const Eigen::Index count = positions.size() / 3;
        if (moving_count < 0) moving_count = count;
        const PairBox box(cell);
        const std::array<bool, 3> periodic{box.periodic(), box.periodic(),
                                           box.periodic()};
        double minimum = 1.0;
        // Candidates come from the neighbour list's own distance; a pair
        // sitting within rounding of its floor must still be ranked by
        // the minimum-image distance below, so the list reaches past the
        // largest floor. A pair beyond its floor leaves the minimum at one.
        const double candidate_cutoff = 1.125 * cutoff_;
        for (const auto& pair: cutoffNeighbors(positions.data(), count, cell,
                                               periodic, candidate_cutoff)) {
            if (pair.first == pair.second ||
                std::min(pair.first, pair.second) >=
                    static_cast<std::size_t>(moving_count))
                continue;
            const double bound = floor(pair.first, pair.second);
            if (!(bound > 0.0)) continue;
            const double r =
                std::sqrt(box.dist2(positions.segment<3>(3 * pair.first),
                                    positions.segment<3>(3 * pair.second)));
            minimum = std::min(minimum, r / bound);
        }
        return minimum;
    }

    /// True when some moving pair sits below its floor.
    [[nodiscard]] bool violated(const Eigen::VectorXd& positions,
                                const std::array<double, 9>& cell,
                                Eigen::Index moving_count = -1) const
    {
        return active() && minimumRatio(positions, cell, moving_count) < 1.0;
    }

    /// Keep a proposed geometry inside the domain (limitPairDistanceStep on
    /// the ratio metric): a seed outside the domain may open its contacts,
    /// never close them further.
    [[nodiscard]] Eigen::VectorXd limitStep(
        const Eigen::VectorXd& positions, const Eigen::VectorXd& proposed,
        const std::array<double, 9>& cell, Eigen::Index moving_count = -1) const
    {
        if (!active()) return proposed;
        return limitPairDistanceStep(
            positions, proposed, 1.0, [&](const Eigen::VectorXd& point) {
                return minimumRatio(point, cell, moving_count);
            });
    }

private:
    double scalar_ = 0.0;
    double cutoff_ = 0.0;
    std::vector<int> atomic_numbers_;
};

}  // namespace gpr::geometry
