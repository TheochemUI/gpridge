// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Shared Cartesian pair-Hessian blocks for residual prior means.
// ZBLPriorMean and MorsePriorMean both emit these; the GP Hessian-vector
// path applies them without knowing which prior produced the pairs.

#ifndef GPR_PRIOR_PRIOR_MEAN_HESSIAN_H_
#define GPR_PRIOR_PRIOR_MEAN_HESSIAN_H_

#include <Eigen/Core>
#include <vector>

namespace gpr {
namespace priors {

struct PriorHessianPair {
    Eigen::Index first;
    Eigen::Index second;
    Eigen::Matrix3d block;
};

/// Apply physical prior curvature without forming a dense Hessian.
template <typename Derived>
[[nodiscard]] inline Eigen::MatrixXd applyPriorHessianPairs(
    const std::vector<PriorHessianPair>& pairs,
    const Eigen::MatrixBase<Derived>& directions)
{
    Eigen::MatrixXd result =
        Eigen::MatrixXd::Zero(directions.rows(), directions.cols());
    for (const auto& pair: pairs) {
        const Eigen::MatrixXd value =
            pair.block * (directions.middleRows(pair.first, 3) -
                          directions.middleRows(pair.second, 3));
        result.middleRows(pair.first, 3) += value;
        result.middleRows(pair.second, 3) -= value;
    }
    return result;
}

}  // namespace priors
}  // namespace gpr

#endif  // GPR_PRIOR_PRIOR_MEAN_HESSIAN_H_
