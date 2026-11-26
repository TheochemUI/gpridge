// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#ifndef GPR_ML_NLML_CURVATURE_H_
#define GPR_ML_NLML_CURVATURE_H_

#include <Eigen/Core>
#include <cmath>
#include <concepts>
#include <limits>

#include "../../structures/Structures.h"

namespace funcmin {

template <typename Holder>
concept NlmlHessianVectorHolder =
    requires(Holder& holder, const Eigen::VectorXd& vector,
             const gpr::EigenMatrix& matrix, Eigen::VectorXd& product) {
        {
            holder.exactNlmlHessianVectorAvailable()
        } -> std::convertible_to<bool>;
        {
            holder.evaluateNlmlHessianVector(vector, matrix, vector, vector,
                                             product)
        } -> std::convertible_to<bool>;
    };

/// True when the optimizer's holder offers the exact Hessian-vector product
/// of the objective it currently evaluates.
template <typename Holder>
[[nodiscard]] bool holderHasNlmlHessianVector(Holder& holder)
{
    if constexpr (NlmlHessianVectorHolder<Holder>) {
        return holder.exactNlmlHessianVectorAvailable();
    } else {
        return false;
    }
}

/// The holder's exact NLML Hessian-vector product H v. False when the holder
/// has no such product, it is unavailable, or it fails or returns a vector of
/// the wrong size or a non-finite one.
template <typename Holder>
bool holderNlmlHessianVector(Holder& holder, const Eigen::VectorXd& x_ind,
                             const gpr::EigenMatrix& x,
                             const Eigen::VectorXd& y,
                             const Eigen::VectorXd& direction,
                             Eigen::VectorXd& product)
{
    if constexpr (NlmlHessianVectorHolder<Holder>) {
        if (!holder.exactNlmlHessianVectorAvailable()) return false;
        return holder.evaluateNlmlHessianVector(x_ind, x, y, direction,
                                                product) &&
               product.size() == direction.size() && product.allFinite();
    } else {
        return false;
    }
}

/// d^T H d from the holder's exact NLML Hessian-vector product. False, with
/// a NaN curvature, when the holder has no such product or it fails.
template <typename Holder>
bool holderNlmlDirectionalCurvature(Holder& holder,
                                    const Eigen::VectorXd& x_ind,
                                    const gpr::EigenMatrix& x,
                                    const Eigen::VectorXd& y,
                                    const Eigen::VectorXd& direction,
                                    double& curvature)
{
    curvature = std::numeric_limits<double>::quiet_NaN();
    Eigen::VectorXd product;
    if (!holderNlmlHessianVector(holder, x_ind, x, y, direction, product)) {
        return false;
    }
    curvature = direction.dot(product);
    return std::isfinite(curvature);
}

}  // namespace funcmin

#endif  // GPR_ML_NLML_CURVATURE_H_
