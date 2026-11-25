// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers

#ifndef GPR_TESTS_IN_RANGE_CANCELLATION_BOUND_H_
#define GPR_TESTS_IN_RANGE_CANCELLATION_BOUND_H_

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>

#include "gpr/ml/gp/StableBasis.h"

namespace gpr::tests {

/// How far below zero the posterior diagonal of a query that is a retained
/// basis column psi_0 can be left by the double-precision subtraction. The
/// exact diagonal is zero. With d_k = 1 / (s_k^2 + sigma2), n the row count,
/// u = eps / 2 and gamma_n = n u / (1 - n u):
///
///  - Z_0 = fl(psi_0 . psi_0) sums n non-negative terms, in whatever order
///    the product kernel takes them, so |Z_0 - q| <= gamma_n q with
///    q = |psi_0|^2. The computed basis column need not have q = 1; the
///    orthonormality defect of the eigensolver is part of q here.
///  - The range term subtracts P = fl(fl(Z_0 d_0) Z_0) <= Z_0^2 d_0 (1+u)^2
///    from the prior d_0. The two lie within a factor of two of each other,
///    so the subtraction is exact and the diagonal is at least
///    -d_0 (Z_0^2 (1+u)^2 - 1) before the other terms.
///  - The other range terms d_k Z_k^2 (k >= 1) and the complement term
///    w_c |R|^2 are non-negative and only lower the diagonal. Z_k and the
///    residual R of the double projection are formed here in long double,
///    and the double results differ from them by at most gamma_n in Z_k and
///    2 n eps in the norm of R.
///
/// The sum of those terms is the returned bound, in the units of the prior.
inline double inRangeDiagonalFloor(const gpr::StableBasisND& basis,
                                   double conditioned_noise)
{
    using Long = long double;
    const Eigen::MatrixXd& psi = basis.leftSingularVectors();
    const Eigen::VectorXd& singular = basis.singularValues();
    const Long eps = std::numeric_limits<double>::epsilon();
    const Long u = eps / 2;
    const Long n = static_cast<Long>(psi.rows());
    const Long gamma_n = n * u / (1 - n * u);
    const Eigen::Index rank = psi.cols();

    Eigen::Matrix<Long, Eigen::Dynamic, 1> column =
        psi.col(0).template cast<Long>();
    Eigen::Matrix<Long, Eigen::Dynamic, 1> projection(rank);
    for (Eigen::Index k = 0; k < rank; ++k)
        projection(k) = psi.col(k).template cast<Long>().dot(column);
    const Long q = projection(0);

    const auto inverse = [&](Eigen::Index k) {
        const Long s = static_cast<Long>(singular(k));
        return 1 / (s * s + static_cast<Long>(conditioned_noise));
    };
    const Long z_max = q * (1 + gamma_n);
    Long bound = inverse(0) * (z_max * z_max * (1 + u) * (1 + u) - 1);
    for (Eigen::Index k = 1; k < rank; ++k) {
        const Long z = std::abs(projection(k)) + gamma_n;
        bound += inverse(k) * z * z;
    }
    Eigen::Matrix<Long, Eigen::Dynamic, 1> residual = column;
    for (Eigen::Index k = 0; k < rank; ++k)
        residual -= psi.col(k).template cast<Long>() * projection(k);
    const Long r = std::sqrt(residual.squaredNorm()) + 2 * n * eps;
    bound +=
        static_cast<Long>(basis.covarianceComplementWeight(conditioned_noise)) *
        r * r;
    return static_cast<double>(std::max<Long>(bound, 0));
}

}  // namespace gpr::tests

#endif
