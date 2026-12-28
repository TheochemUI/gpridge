// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#ifndef GPR_ML_GP_NLMLHESSIANVECTOR_H_
#define GPR_ML_GP_NLMLHESSIANVECTOR_H_

#include <Eigen/Core>
#include <array>
#include <limits>

#include "../../linalg/SafeMath.h"
#include "../../linalg/TeamFactor.h"

namespace gpr::detail {

/// @brief Contract the two traces and two quadratic forms of a mixed derivative.
///
/// A directional curvature uses the same direction for both derivatives.
/// Apply the weights in one dot product so a small term survives cancellation
/// between the two traces or between a trace and a quadratic form.
inline double nlmlDataCurvature(double trace_kernel, double trace_second,
                                const Eigen::VectorXd& first_alpha,
                                const Eigen::VectorXd& beta,
                                const Eigen::MatrixXd& mixed,
                                const Eigen::VectorXd& alpha)
{
    constexpr std::array weights{-0.5, 0.5, 1.0, -0.5};
    const std::array terms{trace_kernel, trace_second,
                           safemath::reproDot(first_alpha, beta),
                           safemath::reproDot(alpha, mixed * alpha)};
    return safemath::reproDot(terms.data(), weights.data(), terms.size());
}

/// @brief One coordinate of H v for the negative log marginal likelihood.
///
/// A = K^{-1}, alpha = A y, beta = A (D alpha), metric = A D A,
/// kernel_derivative = dK/d theta_i, mixed_second = sum_j v_j d^2K/(d theta_i d
/// theta_j).
///
/// (Hv)_i = -1/2 <K_i, A D A> + 1/2 <A, E_i> + (K_i alpha)·beta - 1/2 alpha^T
/// E_i alpha.
///
/// This is the contraction of the observed-information Hessian in
/// python/tests/test_sympy_laplace.py, checked against d/deps of the gradient
/// in python/tests/test_sympy_nlml_hvp.py. The kernel prior is not included.
inline double nlmlHessianVectorComponent(
    const Eigen::MatrixXd& inverse, const Eigen::VectorXd& alpha,
    const Eigen::VectorXd& beta, const Eigen::MatrixXd& metric,
    const Eigen::MatrixXd& kernel_derivative,
    const Eigen::MatrixXd& mixed_second)
{
    const Eigen::Index n = inverse.rows();
    if (n == 0 || inverse.cols() != n || alpha.size() != n ||
        beta.size() != n || metric.rows() != n || metric.cols() != n ||
        kernel_derivative.rows() != n || kernel_derivative.cols() != n ||
        mixed_second.rows() != n || mixed_second.cols() != n) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return nlmlDataCurvature(linalg::hostTraceProduct(metric, kernel_derivative),
                             linalg::hostTraceProduct(inverse, mixed_second),
                             kernel_derivative * alpha, beta, mixed_second,
                             alpha);
}

}  // namespace gpr::detail

#endif  // GPR_ML_GP_NLMLHESSIANVECTOR_H_
