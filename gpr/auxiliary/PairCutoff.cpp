// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include "PairCutoff.h"

#include <Eigen/Eigenvalues>
#include <array>
#include <limits>
#include <utility>

#include "../../structures/Structures.h"
#include "CutoffNeighbors.h"
#include "FarField.h"
#include "MinImage.h"

namespace gpr {

std::vector<CutoffPairFeatures> cutoffPairFeatures(
    const Coord& positions, const AtomsConfiguration& configuration)
{
    if (!(configuration.pair_cutoff > 0.0))
        throw std::invalid_argument(
            "sparse pair features require a finite cutoff");
    return radialPairFeatures(positions, configuration);
}

std::vector<CutoffPairFeatures> radialPairFeatures(
    const Coord& positions, const AtomsConfiguration& configuration)
{
    return radialPairFeatures(positions, configuration, 0.0);
}

std::vector<CutoffPairFeatures> radialPairFeatures(
    const Coord& positions, const AtomsConfiguration& configuration,
    double far_radius)
{
    if (!std::isfinite(far_radius) || far_radius < 0.0)
        throw std::invalid_argument(
            "far-field radius must be finite and nonnegative");
    if (far_radius > 0.0 && configuration.pair_cutoff > 0.0)
        throw std::invalid_argument(
            "far-field compression and pair cutoff are exclusive");
    const PairCutoff cutoff(configuration.pair_cutoff,
                            configuration.pair_cutoff_width);
    const Eigen::Index moving = configuration.atoms_mov.type.size();
    const Eigen::Index frozen = configuration.atoms_froz_active.type.size();
    if (positions.cols() != 3 * moving || !positions.allFinite() ||
        configuration.atoms_froz_active.positions.size() != 3 * frozen)
        throw std::invalid_argument(
            "pair descriptor coordinates have incompatible dimensions");
    std::array<double, 9> cell{};
    std::copy_n(configuration.cell, 9, cell.begin());
    const geometry::PairBox box(cell);
    const std::array<bool, 3> periodic = box.periodicAxes();
    if (configuration.pair_cutoff > 0.0 && box.periodic())
        geometry::PeriodicLattice(cell).requireImageBudget(
            configuration.pair_cutoff);
    std::vector<double> points(3 * (moving + frozen));
    std::copy_n(configuration.atoms_froz_active.positions.data(), 3 * frozen,
                points.data() + 3 * moving);
    // The vocabulary and the far-field tensor depend only on the model.
    // Reuse them for every row, including rows that cross the near/far radius.
    std::vector<std::pair<Eigen::Index, Eigen::Index>> fixed_pairs;
    CutoffPairFeatures linear_features;
    if (configuration.pair_cutoff == 0.0) {
        for (Eigen::Index first = 0; first < moving; ++first) {
            const double* centre =
                far_radius > 0.0 ? aux::farFieldCentre(configuration, first)
                                 : nullptr;
            std::vector<Eigen::Matrix3d> tensors(
                far_radius > 0.0 ? configuration.n_pt : 0,
                Eigen::Matrix3d::Zero());
            for (Eigen::Index second = first + 1; second < moving + frozen;
                 ++second) {
                if (centre && second >= moving) {
                    Eigen::Vector3d displacement;
                    box.displacement(points.data() + 3 * second, centre,
                                     displacement.data());
                    const double r2 = displacement.squaredNorm();
                    if (r2 >= far_radius * far_radius) {
                        const auto type = configuration.pairtype(
                            configuration.atoms_mov.type(first),
                            configuration.atoms_froz_active.type(second -
                                                                 moving));
                        if (type >= 0 && type < configuration.n_pt)
                            tensors[type] += displacement *
                                             displacement.transpose() /
                                             (r2 * r2 * r2);
                        continue;
                    }
                }
                fixed_pairs.emplace_back(first, second);
            }
            for (Eigen::Index type = 0;
                 type < static_cast<Eigen::Index>(tensors.size()); ++type) {
                if (tensors[type].isZero(0.0)) continue;
                const Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> factor(
                    tensors[type]);
                if (factor.info() != Eigen::Success)
                    throw std::runtime_error(
                        "far-field tensor factorization failed");
                const double tolerance =
                    64 * std::numeric_limits<double>::epsilon() *
                    tensors[type].norm();
                if (factor.eigenvalues().minCoeff() < -tolerance)
                    throw std::runtime_error(
                        "far-field tensor is not positive semidefinite");
                for (Eigen::Index dim = 0; dim < 3; ++dim) {
                    // Rounding can put a null eigenvalue just below zero.
                    const double scale =
                        std::sqrt(std::max(0.0, factor.eigenvalues()(dim)));
                    linear_features.push_back(
                        {first, moving + frozen + 3 * type + dim, type, 0.0,
                         scale * factor.eigenvectors().col(dim),
                         Eigen::Matrix3d::Zero()});
                }
            }
        }
    }
    std::vector<CutoffPairFeatures> result(positions.rows());
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        std::copy_n(positions.data() + row * positions.cols(), positions.cols(),
                    points.data());
        auto& features = result[row];
        if (configuration.pair_cutoff > 0.0) {
            struct ShiftedPairEntry {
                Eigen::Index first;
                Eigen::Index second;
                Eigen::Index type;
                Eigen::Vector3d displacement;
            };
            std::vector<ShiftedPairEntry> entries;
            for (const auto& neighbor: geometry::cutoffNeighbors(
                     points.data(), moving + frozen, cell, periodic,
                     configuration.pair_cutoff)) {
                const auto first = static_cast<Eigen::Index>(
                    std::min(neighbor.first, neighbor.second));
                const auto second = static_cast<Eigen::Index>(
                    std::max(neighbor.first, neighbor.second));
                if (first == second || first >= moving) continue;
                const auto first_type = configuration.atoms_mov.type(first);
                const auto second_type =
                    second < moving
                        ? configuration.atoms_mov.type(second)
                        : configuration.atoms_froz_active.type(second - moving);
                const Eigen::Index type =
                    configuration.pairtype(first_type, second_type);
                if (type < 0 || type >= configuration.n_pt) continue;
                // cutoffNeighbors reports x_{neighbor.second} -
                // x_{neighbor.first} + shift * cell; flip when
                // neighbor.first == first so displacement points from second
                // to first (x_first - x_second).
                const int shift_sign =
                    neighbor.first < neighbor.second ? -1 : 1;
                Eigen::Vector3d disp(
                    points[3 * first + 0] - points[3 * second + 0],
                    points[3 * first + 1] - points[3 * second + 1],
                    points[3 * first + 2] - points[3 * second + 2]);
                for (int axis = 0; axis < 3; ++axis) {
                    const double s =
                        static_cast<double>(shift_sign * neighbor.shift[axis]);
                    if (s == 0.0) continue;
                    disp.x() += s * cell[3 * axis + 0];
                    disp.y() += s * cell[3 * axis + 1];
                    disp.z() += s * cell[3 * axis + 2];
                }
                entries.push_back({first, second, type, disp});
            }
            std::sort(entries.begin(), entries.end(),
                      [](const ShiftedPairEntry& a, const ShiftedPairEntry& b) {
                          if (a.first != b.first) return a.first < b.first;
                          if (a.second != b.second) return a.second < b.second;
                          if (a.displacement.x() != b.displacement.x())
                              return a.displacement.x() < b.displacement.x();
                          if (a.displacement.y() != b.displacement.y())
                              return a.displacement.y() < b.displacement.y();
                          return a.displacement.z() < b.displacement.z();
                      });
            features.reserve(entries.size() + linear_features.size());
            for (std::size_t idx = 0; idx < entries.size();) {
                const Eigen::Index first = entries[idx].first;
                const Eigen::Index second = entries[idx].second;
                const Eigen::Index type = entries[idx].type;
                double sum_value = 0.0;
                Eigen::Vector3d sum_gradient = Eigen::Vector3d::Zero();
                Eigen::Matrix3d sum_hessian = Eigen::Matrix3d::Zero();
                bool any_inside = false;
                for (; idx < entries.size() && entries[idx].first == first &&
                       entries[idx].second == second;
                     ++idx) {
                    const Eigen::Vector3d& displacement =
                        entries[idx].displacement;
                    const double radius = displacement.norm();
                    if (radius >= configuration.pair_cutoff) continue;
                    const auto radial = cutoff(radius);
                    const Eigen::Vector3d direction = displacement / radius;
                    sum_value += radial.value;
                    sum_gradient += radial.first * direction;
                    sum_hessian +=
                        (radial.second - radial.first / radius) * direction *
                            direction.transpose() +
                        (radial.first / radius) * Eigen::Matrix3d::Identity();
                    any_inside = true;
                }
                if (any_inside) {
                    features.push_back({first, second, type, sum_value,
                                        sum_gradient, sum_hessian});
                }
            }
        } else {
            features.reserve(fixed_pairs.size() + linear_features.size());
            for (const auto& [first, second]: fixed_pairs) {
                const auto first_type = configuration.atoms_mov.type(first);
                const auto second_type =
                    second < moving
                        ? configuration.atoms_mov.type(second)
                        : configuration.atoms_froz_active.type(second - moving);
                const Eigen::Index type =
                    configuration.pairtype(first_type, second_type);
                if (type < 0 || type >= configuration.n_pt) continue;
                Eigen::Vector3d displacement;
                box.displacement(points.data() + 3 * second,
                                 points.data() + 3 * first,
                                 displacement.data());
                const double radius = displacement.norm();
                const auto radial = cutoff(radius);
                const Eigen::Vector3d direction = displacement / radius;
                const Eigen::Vector3d gradient = radial.first * direction;
                const Eigen::Matrix3d hessian =
                    (radial.second - radial.first / radius) * direction *
                        direction.transpose() +
                    (radial.first / radius) * Eigen::Matrix3d::Identity();
                features.push_back(
                    {first, second, type, radial.value, gradient, hessian});
            }
        }
        for (auto feature: linear_features) {
            Eigen::Vector3d offset;
            box.displacement(aux::farFieldCentre(configuration, feature.first),
                             points.data() + 3 * feature.first, offset.data());
            feature.value = feature.gradient.dot(offset);
            features.push_back(std::move(feature));
        }
        if (!linear_features.empty())
            std::sort(features.begin(), features.end(),
                      [](const auto& a, const auto& b) {
                          return std::make_pair(a.first, a.second) <
                                 std::make_pair(b.first, b.second);
                      });
    }
    return result;
}

std::vector<FieldMatrixd> cutoffPairSquaredDistances(
    const Coord& left, const Coord& right,
    const AtomsConfiguration& configuration, const FieldMatrixd& lengths)
{
    if (!(configuration.pair_cutoff > 0.0))
        throw std::invalid_argument(
            "sparse pair features require a finite cutoff");
    return radialPairSquaredDistances(left, right, configuration, lengths, 0.0);
}

std::vector<FieldMatrixd> radialPairSquaredDistances(
    const Coord& left, const Coord& right,
    const AtomsConfiguration& configuration, const FieldMatrixd& lengths,
    double far_radius)
{
    const Eigen::Index coordinates = 3 * configuration.atoms_mov.type.size();
    if (left.cols() < coordinates || right.cols() < coordinates)
        throw std::invalid_argument(
            "pair distance rows do not contain every moving coordinate");
    // Covariance assembly appends observation/channel indices to each row.
    const auto left_features = radialPairFeatures(left.leftCols(coordinates),
                                                  configuration, far_radius);
    const auto right_features = radialPairFeatures(right.leftCols(coordinates),
                                                   configuration, far_radius);
    const Eigen::Index types =
        lengths.size() == 1 ? configuration.n_pt : lengths.size();
    std::vector<FieldMatrixd> result(
        types, FieldMatrixd::Zero(left.rows(), right.rows()));
    for (Eigen::Index i = 0; i < left.rows(); ++i) {
        for (Eigen::Index j = 0; j < right.rows(); ++j) {
            forEachCutoffPair(
                left_features[i], right_features[j],
                [&](const CutoffPairFeature* a, const CutoffPairFeature* b) {
                    const Eigen::Index type = a ? a->type : b->type;
                    if (type >= types) return;
                    const double length =
                        lengths.data()[lengths.size() == 1 ? 0 : type];
                    const double delta =
                        (a ? a->value : 0.0) - (b ? b->value : 0.0);
                    result[type](i, j) +=
                        2.0 * delta * delta / (length * length);
                });
        }
    }
    return result;
}

}  // namespace gpr
