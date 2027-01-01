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
#include <vector>

namespace gpr {
namespace priors {

/// @brief Pair term of a prior Hessian.
///
/// When `cartesian` is false, `block` acts on x_first - x_second. A negative
/// second is a fixed partner, so the block acts on x_first alone. When
/// `cartesian` is true, `block` is the Cartesian Hessian block that adds
/// at (first, second) and both indices are moving coordinates.
struct PriorHessianPair {
    Eigen::Index first = 0;
    Eigen::Index second = 0;
    Eigen::Matrix3d block = Eigen::Matrix3d::Zero();
    bool cartesian = false;
};

/// @brief Apply physical prior curvature without forming a dense Hessian.
template <typename Derived>
[[nodiscard]] inline Eigen::MatrixXd applyPriorHessianPairs(
    const std::vector<PriorHessianPair>& pairs,
    const Eigen::MatrixBase<Derived>& directions)
{
    Eigen::MatrixXd result =
        Eigen::MatrixXd::Zero(directions.rows(), directions.cols());
    for (const auto& pair: pairs) {
        if (pair.cartesian) {
            if (pair.second < 0) continue;
            result.middleRows(pair.first, 3) +=
                pair.block * directions.middleRows(pair.second, 3);
            continue;
        }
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

/// @brief Add the same pair blocks to a dense Cartesian Hessian.
inline void addPriorHessianPairs(const std::vector<PriorHessianPair>& pairs,
                                 Eigen::MatrixXd& hessian)
{
    for (const auto& pair: pairs) {
        if (pair.cartesian) {
            if (pair.second < 0) continue;
            hessian.block<3, 3>(pair.first, pair.second) += pair.block;
            continue;
        }
        hessian.block<3, 3>(pair.first, pair.first) += pair.block;
        if (pair.second < 0) continue;
        hessian.block<3, 3>(pair.first, pair.second) -= pair.block;
        hessian.block<3, 3>(pair.second, pair.first) -= pair.block;
        hessian.block<3, 3>(pair.second, pair.second) += pair.block;
    }
}

}  // namespace priors
}  // namespace gpr

#endif  // GPR_PRIOR_PRIOR_MEAN_HESSIAN_H_
