// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include "PairCutoff.h"

#include <array>
#include <utility>

#include "../../structures/Structures.h"
#include "CutoffNeighbors.h"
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
    const std::array<bool, 3> periodic{box.periodic(), box.periodic(),
                                       box.periodic()};
    std::vector<double> points(3 * (moving + frozen));
    std::copy_n(configuration.atoms_froz_active.positions.data(), 3 * frozen,
                points.data() + 3 * moving);
    std::vector<CutoffPairFeatures> result(positions.rows());
    for (Eigen::Index row = 0; row < positions.rows(); ++row) {
        std::copy_n(positions.data() + row * positions.cols(), positions.cols(),
                    points.data());
        std::vector<std::pair<Eigen::Index, Eigen::Index>> pairs;
        if (configuration.pair_cutoff > 0.0) {
            for (const auto& neighbor:
                 geometry::cutoffNeighbors(points.data(), moving + frozen, cell,
                                           periodic, configuration.pair_cutoff)) {
                const auto first = static_cast<Eigen::Index>(
                    std::min(neighbor.first, neighbor.second));
                const auto second = static_cast<Eigen::Index>(
                    std::max(neighbor.first, neighbor.second));
                if (first == second || first >= moving) continue;
                pairs.emplace_back(first, second);
            }
        } else {
            for (Eigen::Index first = 0; first < moving; ++first)
                for (Eigen::Index second = first + 1; second < moving + frozen;
                     ++second)
                    pairs.emplace_back(first, second);
        }
        std::sort(pairs.begin(), pairs.end());
        pairs.erase(std::unique(pairs.begin(), pairs.end()), pairs.end());
        auto& features = result[row];
        features.reserve(pairs.size());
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
            box.displacement(points.data() + 3 * second,
                             points.data() + 3 * first, displacement.data());
            const double radius = displacement.norm();
            if (configuration.pair_cutoff > 0.0 &&
                radius >= configuration.pair_cutoff) continue;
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
    return result;
}

std::vector<FieldMatrixd> cutoffPairSquaredDistances(
    const Coord& left, const Coord& right,
    const AtomsConfiguration& configuration, const FieldMatrixd& lengths)
{
    const Eigen::Index coordinates = 3 * configuration.atoms_mov.type.size();
    if (left.cols() < coordinates || right.cols() < coordinates)
        throw std::invalid_argument(
            "pair distance rows do not contain every moving coordinate");
    // Covariance assembly appends observation/channel indices to each row.
    const auto left_features =
        cutoffPairFeatures(left.leftCols(coordinates), configuration);
    const auto right_features =
        cutoffPairFeatures(right.leftCols(coordinates), configuration);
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
