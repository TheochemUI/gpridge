// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
//
// Shared Cartesian pair-Hessian blocks for residual prior means.
// ZBLPriorMean and MorsePriorMean both emit these; the GP Hessian-vector
// path applies them without knowing which prior produced the pairs.

#ifndef GPR_PRIOR_PRIOR_MEAN_HESSIAN_H_
#define GPR_PRIOR_PRIOR_MEAN_HESSIAN_H_

#include <Eigen/Core>
#include <functional>
#include <utility>
#include <vector>

namespace gpr {
namespace priors {

/// Pair term of a prior Hessian: block acts on x_first - x_second. A
/// negative second is a fixed partner, so the block acts on x_first alone.
struct PriorHessianPair {
    Eigen::Index first;
    Eigen::Index second;
    Eigen::Matrix3d block;
};

/// A prior's physical energy-Hessian action at one fixed geometry. Pair
/// priors and engine-backed priors share this interface.
using PriorHessianAction =
    std::function<Eigen::MatrixXd(const Eigen::MatrixXd&)>;

/// Apply physical prior curvature without forming a dense Hessian.
template <typename Derived>
[[nodiscard]] inline Eigen::MatrixXd applyPriorHessianPairs(
    const std::vector<PriorHessianPair>& pairs,
    const Eigen::MatrixBase<Derived>& directions)
{
    Eigen::MatrixXd result =
        Eigen::MatrixXd::Zero(directions.rows(), directions.cols());
    for (const auto& pair: pairs) {
        if (pair.second < 0) {
            result.middleRows(pair.first, 3) +=
                pair.block * directions.middleRows(pair.first, 3);
            continue;
        }
        const Eigen::MatrixXd value =
            pair.block * (directions.middleRows(pair.first, 3) -
                          directions.middleRows(pair.second, 3));
        result.middleRows(pair.first, 3) += value;
        result.middleRows(pair.second, 3) -= value;
    }
    return result;
}

[[nodiscard]] inline PriorHessianAction makePriorHessianPairAction(
    std::vector<PriorHessianPair> pairs)
{
    if (pairs.empty()) return {};
    return [pairs = std::move(pairs)](const Eigen::MatrixXd& directions) {
        return applyPriorHessianPairs(pairs, directions);
    };
}

}  // namespace priors
}  // namespace gpr

#endif  // GPR_PRIOR_PRIOR_MEAN_HESSIAN_H_
