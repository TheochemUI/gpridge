// SPDX-License-Identifier: MIT
/** \file
 * \warning Experimental instanton and quantum-path work in progress. These
 * interfaces may change.
 */
#pragma once
#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>

namespace gpr::quantum {
inline bool sameGPBandPoint(const Eigen::VectorXd& left,
                            const Eigen::VectorXd& right)
{
    return left.size() > 0 && left.size() == right.size() &&
           (left - right).cwiseAbs().maxCoeff() <=
               128 * std::numeric_limits<double>::epsilon() *
                   std::max({1., left.cwiseAbs().maxCoeff(),
                             right.cwiseAbs().maxCoeff()});
}
struct GPBandNodeScore {
    std::size_t node{};
    double forceVariance{};
};

// The unprojected band-action gradient has variance trace
// sum_j w_j^2 tr(C_jj), including correlated nodes. Orthogonal phase
// projection cannot increase that trace. The score ranks marginal
// contributions; it does not certify the error of a native force.
inline std::vector<GPBandNodeScore> selectGPBandNodes(
    const std::vector<Eigen::VectorXd>& points,
    const std::vector<double>& massGradientVariance,
    const Eigen::VectorXd& weights,
    const std::vector<Eigen::VectorXd>& measured, std::size_t maximumNodes)
{
    if (points.empty() || points.size() != massGradientVariance.size() ||
        weights.size() != static_cast<Eigen::Index>(points.size()) ||
        !weights.allFinite() || (weights.array() < 0).any())
        throw std::invalid_argument(
            "Matching finite band acquisition inputs required");
    const auto d = points.front().size();
    if (!d)
        throw std::invalid_argument(
            "Nonempty band acquisition coordinates required");
    for (const auto& point: measured)
        if (point.size() != d || !point.allFinite())
            throw std::invalid_argument(
                "Matching finite measured coordinates required");
    std::vector<GPBandNodeScore> scores;
    for (std::size_t j = 0; j < points.size(); ++j) {
        if (points[j].size() != d || !points[j].allFinite() ||
            !(massGradientVariance[j] >= 0) ||
            !std::isfinite(massGradientVariance[j]))
            throw std::invalid_argument(
                "Finite nonnegative band force variance required");
        if (std::any_of(measured.begin(), measured.end(),
                        [&](const auto& point) {
                            return sameGPBandPoint(point, points[j]);
                        }))
            continue;
        const double contribution =
            weights[j] * weights[j] * massGradientVariance[j];
        if (!std::isfinite(contribution))
            throw std::overflow_error(
                "Band acquisition score exceeds arithmetic range");
        const auto found =
            std::find_if(scores.begin(), scores.end(), [&](const auto& score) {
                return sameGPBandPoint(points[score.node], points[j]);
            });
        if (found == scores.end())
            scores.push_back({j, contribution});
        else {
            found->forceVariance += contribution;
            if (!std::isfinite(found->forceVariance))
                throw std::overflow_error(
                    "Grouped band acquisition score exceeds arithmetic range");
        }
    }
    std::stable_sort(scores.begin(), scores.end(),
                     [](const auto& left, const auto& right) {
                         return left.forceVariance > right.forceVariance;
                     });
    scores.erase(std::remove_if(scores.begin(), scores.end(),
                                [](const auto& score) {
                                    return score.forceVariance == 0;
                                }),
                 scores.end());
    if (scores.size() > maximumNodes) scores.resize(maximumNodes);
    return scores;
}
}  // namespace gpr::quantum
