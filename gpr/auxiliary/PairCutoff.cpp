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
    // One moving atom and no frozen partner is a chart, including 2D. A
    // non-finite coordinate is a pole, not a shape error.
    const bool one_atom_chart = moving <= 1 && frozen == 0;
    const bool packed_subset = positions.cols() > 0 &&
                               positions.cols() % 3 == 0 &&
                               positions.cols() < 3 * moving;
    if ((!one_atom_chart && !packed_subset && positions.cols() != 3 * moving) ||
        (frozen > 0 &&
         configuration.atoms_froz_active.positions.size() < 3 * frozen))
        throw std::invalid_argument(
            "pair descriptor coordinates have incompatible dimensions");
    std::array<double, 9> cell{};
    std::copy_n(configuration.cell, 9, cell.begin());
    const geometry::PairBox box(cell);
    const std::array<bool, 3> periodic = box.periodicAxes();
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
                        if (type >= 0 &&
                            static_cast<Index_t>(type) < configuration.n_pt) {
                            const double r6 = r2 * r2 * r2;
                            if (!(r2 > 0.0) || !std::isfinite(r2) ||
                                !(r6 > 0.0) || !std::isfinite(r6))
                                continue;
                            tensors[type] +=
                                displacement * displacement.transpose() / r6;
                        }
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
        const Eigen::Index atom_cols =
            positions.cols() < 3 * moving ? positions.cols() : 3 * moving;
        if (atom_cols > 0)
            std::copy_n(positions.data() + row * positions.cols(), atom_cols,
                        points.data());
        std::vector<std::pair<Eigen::Index, Eigen::Index>> pairs;
        if (configuration.pair_cutoff > 0.0) {
            for (const auto& neighbor: geometry::cutoffNeighbors(
                     points.data(), moving + frozen, cell, periodic,
                     configuration.pair_cutoff)) {
                const auto first = static_cast<Eigen::Index>(
                    std::min(neighbor.first, neighbor.second));
                const auto second = static_cast<Eigen::Index>(
                    std::max(neighbor.first, neighbor.second));
                if (first == second || first >= moving) continue;
                pairs.emplace_back(first, second);
            }
            std::sort(pairs.begin(), pairs.end());
            pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        } else {
            pairs = fixed_pairs;
        }
        auto& features = result[row];
        features.reserve(pairs.size() + linear_features.size());
        for (const auto& [first, second]: pairs) {
            const auto first_type = configuration.atoms_mov.type(first);
            const auto second_type =
                second < moving
                    ? configuration.atoms_mov.type(second)
                    : configuration.atoms_froz_active.type(second - moving);
            const Eigen::Index type =
                configuration.pairtype(first_type, second_type);
            if (type < 0 || type >= configuration.n_pt) continue;
            Eigen::Vector3d displacement;
            if (second < moving) {
                // Match PairLocalKernel and SexpatOperator by querying
                // moving-moving pairs in canonical low -> high index order.
                box.displacement(points.data() + 3 * first,
                                 points.data() + 3 * second,
                                 displacement.data());
                displacement = -displacement;
            } else {
                box.displacement(points.data() + 3 * second,
                                 points.data() + 3 * first,
                                 displacement.data());
            }
            const double radius = displacement.norm();
            if (configuration.pair_cutoff > 0.0 &&
                radius >= configuration.pair_cutoff)
                continue;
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
    const Eigen::Index listed = configuration.atoms_mov.type.size();
    const Eigen::Index width =
        left.cols() < right.cols() ? left.cols() : right.cols();
    const bool one_atom_chart =
        listed <= 1 && configuration.atoms_froz_active.type.size() == 0;
    Eigen::Index coordinates = 3 * listed;
    if (one_atom_chart) {
        coordinates = width;
    } else if (width < coordinates) {
        if (!(width > 0 && width % 3 == 0))
            throw std::invalid_argument(
                "pair distance rows do not contain every moving coordinate");
        coordinates = width;
    }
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
                    if (type < 0 || type >= types) return;
                    const double length =
                        lengths.data()[lengths.size() == 1 ? 0 : type];
                    // +Inf masks that pair type: 1/inf^2 is an exact zero.
                    double inv_length2 = 0.0;
                    if (std::isinf(length) && length > 0.0) {
                        inv_length2 = 0.0;
                    } else if (!(length > 0.0) || !std::isfinite(length)) {
                        throw std::invalid_argument(
                            "pair lengthscale must be finite and nonzero");
                    } else {
                        inv_length2 = 1.0 / (length * length);
                        if (!std::isfinite(inv_length2))
                            throw std::invalid_argument(
                                "pair lengthscale underflows the squared "
                                "distance");
                    }
                    const double delta =
                        (a ? a->value : 0.0) - (b ? b->value : 0.0);
                    result[type](i, j) += 2.0 * delta * delta * inv_length2;
                });
        }
    }
    return result;
}

}  // namespace gpr
