// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#ifndef GPR_AUXILIARY_PAIRCUTOFF_H_
#define GPR_AUXILIARY_PAIRCUTOFF_H_

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

#include "../../data_types/Coord.h"

namespace gpr {
struct AtomsConfiguration;

struct RadialPairFeature {
    double value;
    double first;
    double second;
};

/// Compact inverse distance with matching value, slope, and curvature at
/// both ends of a quintic switching shell. A zero cutoff is unbounded.
class PairCutoff {
public:
    explicit PairCutoff(double radius, double width = 0.0)
        : radius_(radius), width_(width)
    {
        if (!std::isfinite(radius_) || radius_ < 0.0 ||
            !std::isfinite(width_) || width_ < 0.0)
            throw std::invalid_argument(
                "pair cutoff and width must be finite and nonnegative");
        if (radius_ == 0.0) return;
        if (width_ == 0.0) width_ = std::min(1.0, 0.2 * radius_);
        if (!(width_ > 0.0) || width_ >= radius_)
            throw std::invalid_argument(
                "pair cutoff width must lie between zero and the cutoff");
    }

    [[nodiscard]] RadialPairFeature operator()(double radius) const
    {
        if (!(radius > 0.0) || !std::isfinite(radius))
            throw std::invalid_argument(
                "pair distance must be finite and positive");
        if (radius_ > 0.0 && radius >= radius_) return {0.0, 0.0, 0.0};
        const double inverse = 1.0 / radius;
        if (radius_ == 0.0 || radius <= radius_ - width_)
            return {inverse, -inverse * inverse,
                    2.0 * inverse * inverse * inverse};
        const double u = (radius_ - radius) / width_;
        const double v = 1.0 - u;
        const double value =
            u * u * u * std::fma(v, std::fma(6.0, v, 3.0), 1.0);
        const double first = -30.0 * u * u * v * v / width_;
        const double second = 60.0 * u * v * (v - u) / (width_ * width_);
        return {
            value * inverse, (first - value * inverse) * inverse,
            (second - 2.0 * first * inverse + 2.0 * value * inverse * inverse) *
                inverse};
    }

private:
    double radius_;
    double width_;
};

/// Sparse pair feature in a fixed atom-index vocabulary. Frozen atoms follow
/// the moving atoms in the index space and have no independent coordinates.
struct CutoffPairFeature {
    Eigen::Index first;
    Eigen::Index second;
    Eigen::Index type;
    double value;
    Eigen::Vector3d gradient;
    Eigen::Matrix3d hessian;

    [[nodiscard]] double derivative(Eigen::Index coordinate) const
    {
        const Eigen::Index atom = coordinate / 3;
        if (atom == first) return gradient(coordinate % 3);
        if (atom == second) return -gradient(coordinate % 3);
        return 0.0;
    }
};

using CutoffPairFeatures = std::vector<CutoffPairFeature>;

/// Radial features with analytic Cartesian curvature. A positive cutoff
/// selects neighbours; zero retains every active moving-atom pair.
[[nodiscard]] std::vector<CutoffPairFeatures> radialPairFeatures(
    const Coord& positions, const AtomsConfiguration& configuration);

/// A positive far radius compresses distant frozen atoms into linear
/// features in the fixed reference chart. It cannot be combined with a cutoff.
[[nodiscard]] std::vector<CutoffPairFeatures> radialPairFeatures(
    const Coord& positions, const AtomsConfiguration& configuration,
    double far_radius);

/// Visit the union of two sparse feature rows in their common pair vocabulary.
template <typename Function>
void forEachCutoffPair(const CutoffPairFeatures& left,
                       const CutoffPairFeatures& right, Function&& function)
{
    std::size_t i = 0, j = 0;
    const auto key = [](const CutoffPairFeature& pair) {
        return std::make_pair(pair.first, pair.second);
    };
    while (i < left.size() || j < right.size()) {
        if (j == right.size() ||
            (i < left.size() && key(left[i]) < key(right[j]))) {
            function(&left[i++], nullptr);
        } else if (i == left.size() || key(right[j]) < key(left[i])) {
            function(nullptr, &right[j++]);
        } else {
            function(&left[i++], &right[j++]);
        }
    }
}

/// Sorted pair features for each configuration; absent pairs are exact zeros.
std::vector<CutoffPairFeatures> cutoffPairFeatures(
    const Coord& positions, const AtomsConfiguration& configuration);

/// Per-pairtype contributions to the Sexpat squared distance, 2
/// sum(delta^2/l^2).
std::vector<FieldMatrixd> cutoffPairSquaredDistances(
    const Coord& left, const Coord& right,
    const AtomsConfiguration& configuration, const FieldMatrixd& lengths);

std::vector<FieldMatrixd> radialPairSquaredDistances(
    const Coord& left, const Coord& right,
    const AtomsConfiguration& configuration, const FieldMatrixd& lengths,
    double far_radius);

}  // namespace gpr

#endif  // GPR_AUXILIARY_PAIRCUTOFF_H_
