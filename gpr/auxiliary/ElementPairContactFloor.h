// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#pragma once

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../linalg/SafeMath.h"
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
///
/// The covalent radii describe chemical bonding, not every potential: a
/// Lennard-Jones solid labelled Ar with sigma = 1 A holds its atoms 1.12 A
/// apart, inside the 1.59 A Ar-Ar onset. calibrateToGeometries checks the
/// floor against geometries the potential itself treats as ordinary (the
/// relaxed endpoints). A pair type whose shortest contact there sits below
/// its onset takes that contact in place of the covalent sum, keeping the
/// same onset fraction of it; pair types the endpoints respect keep their
/// covalent floor.
class ElementPairContactFloor {
public:
    ElementPairContactFloor() = default;
    ElementPairContactFloor(double scalar_floor,
                            std::vector<int> atomic_numbers)
        : atomic_numbers_(std::move(atomic_numbers))
    {
        if (!std::isfinite(scalar_floor))
            throw std::invalid_argument("contact floor must be finite");
        scalar_ = scalar_floor > 0.0 ? scalar_floor : 0.0;
        for (std::size_t i = 0; i < atomic_numbers_.size(); ++i)
            for (std::size_t j = i + 1; j < atomic_numbers_.size(); ++j)
                cutoff_ = std::max(cutoff_, floor(i, j));
        cutoff_ = std::max(cutoff_, scalar_);
        if (!std::isfinite(cutoff_))
            throw std::invalid_argument("contact floor must be finite");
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
        if (i < atomic_numbers_.size() && j < atomic_numbers_.size())
            bound = std::max(
                bound, elementFloor(atomic_numbers_[i], atomic_numbers_[j]));
        return bound;
    }

    /// Element floor of the pair type (Zi, Zj) without the scalar bound:
    /// the ZBL repulsion onset, or the calibrated value for a pair type the
    /// reference geometries showed closer than its onset.
    [[nodiscard]] double elementFloor(int Zi, int Zj) const noexcept
    {
        const std::pair<int, int> key{std::min(Zi, Zj), std::max(Zi, Zj)};
        for (const auto& entry: calibrated_)
            if (entry.first == key) return entry.second;
        return priors::ZBLPriorMean::repulsionOnsetRadius(Zi, Zj);
    }

    /// Recalibrate the element floors against reference geometries (each
    /// laid out like the positions minimumRatio takes) that the potential
    /// treats as ordinary. For each pair type with a moving pair below its
    /// onset, the shortest such contact replaces the covalent sum, so the
    /// floor becomes the same onset fraction of that contact. Floors the
    /// references respect are left alone, as is the scalar bound.
    void calibrateToGeometries(const std::vector<Eigen::VectorXd>& references,
                               const std::array<double, 9>& cell,
                               Eigen::Index moving_count = -1)
    {
        if (atomic_numbers_.empty() || !(cutoff_ > 0.0) ||
            !std::isfinite(cutoff_))
            return;
        std::vector<std::pair<std::pair<int, int>, double>> shortest;
        for (const Eigen::VectorXd& positions: references) {
            if (positions.size() % 3 != 0 || !positions.allFinite() ||
                positions.size() / 3 !=
                    static_cast<Eigen::Index>(atomic_numbers_.size()))
                continue;
            const Eigen::Index count = positions.size() / 3;
            const Eigen::Index moving =
                moving_count < 0 ? count : std::min(moving_count, count);
            const PairBox box(cell);
            const auto record_pair = [&](std::size_t i, std::size_t j) {
                const int zi = atomic_numbers_[i];
                const int zj = atomic_numbers_[j];
                const double onset =
                    priors::ZBLPriorMean::repulsionOnsetRadius(zi, zj);
                if (!(onset > 0.0)) return;
                const double r =
                    std::sqrt(box.dist2(positions.segment<3>(3 * i),
                                        positions.segment<3>(3 * j)));
                if (!(r > 0.0) || r >= onset) return;
                const std::pair<int, int> key{std::min(zi, zj),
                                              std::max(zi, zj)};
                auto it = std::find_if(
                    shortest.begin(), shortest.end(),
                    [&](const auto& entry) { return entry.first == key; });
                if (it == shortest.end())
                    shortest.emplace_back(key, r);
                else
                    it->second = std::min(it->second, r);
            };
            if (count <= 64) {
                for (Eigen::Index i = 0; i < moving; ++i)
                    for (Eigen::Index j = i + 1; j < count; ++j)
                        record_pair(static_cast<std::size_t>(i),
                                    static_cast<std::size_t>(j));
            } else {
                for (const auto& pair:
                     cutoffNeighbors(positions.data(), count, cell,
                                     box.periodicAxes(), 1.125 * cutoff_)) {
                    if (pair.first == pair.second ||
                        std::min(pair.first, pair.second) >=
                            static_cast<std::size_t>(moving))
                        continue;
                    record_pair(pair.first, pair.second);
                }
            }
        }
        for (const auto& shortest_entry: shortest) {
            const std::pair<int, int>& key = shortest_entry.first;
            const double contact = shortest_entry.second;
            const double covalent_sum =
                priors::ZBLPriorMean::covalentRadius(key.first) +
                priors::ZBLPriorMean::covalentRadius(key.second);
            if (!(covalent_sum > 0.0)) continue;
            const double onset = priors::ZBLPriorMean::repulsionOnsetRadius(
                key.first, key.second);
            const double calibrated = onset * contact / covalent_sum;
            if (!(calibrated > 0.0) || !std::isfinite(calibrated)) continue;
            auto it = std::find_if(
                calibrated_.begin(), calibrated_.end(),
                [&](const auto& entry) { return entry.first == key; });
            if (it == calibrated_.end())
                calibrated_.emplace_back(key, calibrated);
            else
                it->second = std::min(it->second, calibrated);
        }
        cutoff_ = scalar_;
        for (std::size_t i = 0; i < atomic_numbers_.size(); ++i)
            for (std::size_t j = i + 1; j < atomic_numbers_.size(); ++j)
                cutoff_ = std::max(cutoff_, floor(i, j));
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
        const std::array<bool, 3> periodic = box.periodicAxes();
        double minimum = 1.0;
        // Candidates come from the neighbour list's own distance; a pair
        // sitting within rounding of its floor must still be ranked by
        // the minimum-image distance below, so the list reaches past the
        // largest floor. A pair beyond its floor leaves the minimum at one.
        const double candidate_cutoff = 1.125 * cutoff_;
        if (!(candidate_cutoff > 0.0) || !std::isfinite(candidate_cutoff))
            return 0.0;
        const Eigen::Index moving = std::min(moving_count, count);
        if (count <= 64) {
            const double cut2 = candidate_cutoff * candidate_cutoff;
            const bool check_cut2 = std::isfinite(cut2);
            for (Eigen::Index i = 0; i < moving; ++i) {
                for (Eigen::Index j = i + 1; j < count; ++j) {
                    const double bound =
                        floor(static_cast<std::size_t>(i),
                              static_cast<std::size_t>(j));
                    if (!(bound > 0.0)) continue;
                    const double d2 = box.dist2(positions.segment<3>(3 * i),
                                                positions.segment<3>(3 * j));
                    if (check_cut2 && d2 > cut2) continue;
                    minimum = std::min(minimum, std::sqrt(d2) / bound);
                }
            }
            return minimum;
        }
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

    /// Keep the full Cartesian step inside the contact domain. Checking only
    /// the endpoint permits a long step to pass through a contact and emerge
    /// on the other side with a feasible pair distance.
    [[nodiscard]] Eigen::VectorXd limitStep(
        const Eigen::VectorXd& positions, const Eigen::VectorXd& proposed,
        const std::array<double, 9>& cell, Eigen::Index moving_count = -1) const
    {
        if (!active()) return proposed;
        if (positions.size() != proposed.size() || positions.size() % 3 != 0 ||
            !positions.allFinite() || !proposed.allFinite())
            return positions;

        const Eigen::Index count = positions.size() / 3;
        if (moving_count < 0) moving_count = count;
        moving_count = std::min(moving_count, count);
        const double start_ratio = minimumRatio(positions, cell, moving_count);
        const Eigen::VectorXd displacement = proposed - positions;
        double maximum_atom_step = 0.0;
        for (Eigen::Index atom = 0; atom < count; ++atom)
            maximum_atom_step = std::max(
                maximum_atom_step, displacement.segment<3>(3 * atom).norm());

        Eigen::VectorXd path_endpoint = proposed;
        const double candidate_cutoff = cutoff_ + 2.0 * maximum_atom_step;
        if (std::isfinite(candidate_cutoff) && candidate_cutoff > 0.0) {
            const std::array<bool, 3> periodic = PairBox(cell).periodicAxes();
            double first_contact = 1.0;
            for (const auto& pair: cutoffNeighbors(
                     positions.data(), static_cast<std::size_t>(count), cell,
                     periodic, candidate_cutoff)) {
                if (pair.first == pair.second ||
                    std::min(pair.first, pair.second) >=
                        static_cast<std::size_t>(moving_count))
                    continue;
                const double pair_floor = floor(pair.first, pair.second);
                if (!(pair_floor > 0.0)) continue;

                const Eigen::Index first =
                    static_cast<Eigen::Index>(pair.first);
                const Eigen::Index second =
                    static_cast<Eigen::Index>(pair.second);
                const Eigen::Vector3d relative =
                    positions.segment<3>(3 * second) -
                    positions.segment<3>(3 * first) +
                    pair.shift[0] * Eigen::Vector3d(cell[0], cell[1], cell[2]) +
                    pair.shift[1] * Eigen::Vector3d(cell[3], cell[4], cell[5]) +
                    pair.shift[2] * Eigen::Vector3d(cell[6], cell[7], cell[8]);
                const double relative_distance = relative.norm();
                const double bound =
                    std::min(pair_floor * start_ratio, relative_distance);
                if (!(bound > 0.0)) continue;
                const Eigen::Vector3d relative_step =
                    displacement.segment<3>(3 * second) -
                    displacement.segment<3>(3 * first);
                const double quadratic = relative_step.squaredNorm();
                if (!(quadratic > 0.0) || !std::isfinite(quadratic)) continue;
                const double linear = 2.0 * relative.dot(relative_step);
                const double constant =
                    std::max(0.0, relative.squaredNorm() - bound * bound);
                double entry = std::numeric_limits<double>::infinity();
                if (constant == 0.0) {
                    if (linear < 0.0) entry = 0.0;
                } else if (linear < 0.0) {
                    const auto roots = gpr::safemath::solveQuadraticReal(
                        quadratic, linear, constant);
                    if (roots.has_value() && std::isfinite(roots->first) &&
                        roots->first >= 0.0) {
                        entry = roots->first;
                    }
                }
                if (entry >= 0.0 && entry < first_contact)
                    first_contact = std::nextafter(entry, 0.0);
            }
            if (first_contact < 1.0)
                path_endpoint = positions + first_contact * displacement;
        }

        return limitPairDistanceStep(
            positions, path_endpoint, 1.0, [&](const Eigen::VectorXd& point) {
                return minimumRatio(point, cell, moving_count);
            });
    }

private:
    double scalar_ = 0.0;
    double cutoff_ = 0.0;
    std::vector<int> atomic_numbers_;
    std::vector<std::pair<std::pair<int, int>, double>> calibrated_;
};

}  // namespace gpr::geometry
