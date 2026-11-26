// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.
#ifndef GPR_ML_GP_NLMLHESSIANVECTOR_H_
#define GPR_ML_GP_NLMLHESSIANVECTOR_H_

#include <Eigen/Core>
#include <limits>

namespace gpr::detail {

/// One coordinate of H v for the negative log marginal likelihood.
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
    const double trace_kernel = metric.cwiseProduct(kernel_derivative).sum();
    const double trace_second = inverse.cwiseProduct(mixed_second).sum();
    const double quadratic = (kernel_derivative * alpha).dot(beta);
    const double second_quadratic = alpha.dot(mixed_second * alpha);
    return -0.5 * trace_kernel + 0.5 * trace_second + quadratic -
           0.5 * second_quadratic;
}

}  // namespace gpr::detail

#endif  // GPR_ML_GP_NLMLHESSIANVECTOR_H_
