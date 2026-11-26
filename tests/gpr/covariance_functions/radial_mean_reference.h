// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Independent posterior mean of a radial kernel (squared exponential or
// Matern 5/2) pulled back through an affine chart z = N^T (x - anchor), with
// energy and gradient data. Written for any scalar type so nested Eigen
// AutoDiff can differentiate it; the gradient-data term uses the kernel's
// first radial derivative only.

#ifndef GPR_TESTS_RADIAL_MEAN_REFERENCE_H_
#define GPR_TESTS_RADIAL_MEAN_REFERENCE_H_

#include <Eigen/Dense>
#include <cmath>
#include <unsupported/Eigen/AutoDiff>

namespace radial_mean_reference {

using Inner = Eigen::AutoDiffScalar<Eigen::VectorXd>;
using Outer = Eigen::AutoDiffScalar<Eigen::Matrix<Inner, Eigen::Dynamic, 1>>;

enum class Shape { SquaredExponential, Matern52 };

/// weights = [E (n); G channel d at (d + 1) n + j], as the GP stores them.
template <typename T>
T mean(Shape shape, double variance, double length,
       const Eigen::MatrixXd& basis, const Eigen::VectorXd& anchor,
       const Eigen::MatrixXd& training, const Eigen::VectorXd& weights,
       const Eigen::Matrix<T, Eigen::Dynamic, 1>& x)
{
    using std::exp;
    using std::sqrt;
    const Eigen::Index n = training.rows(), dof = training.cols();
    const Eigen::Matrix<T, Eigen::Dynamic, 1> q =
        basis.transpose().cast<T>() * (x - anchor.cast<T>());
    T total = T(0.0);
    for (Eigen::Index j = 0; j < n; ++j) {
        const Eigen::VectorXd zj =
            basis.transpose() * (training.row(j).transpose() - anchor);
        Eigen::VectorXd g(dof);
        for (Eigen::Index d = 0; d < dof; ++d)
            g(d) = weights((d + 1) * n + j);
        const Eigen::VectorXd cj = basis.transpose() * g;
        const Eigen::Matrix<T, Eigen::Dynamic, 1> d = q - zj.cast<T>();
        const T r = sqrt(d.squaredNorm());
        T k, f1;
        if (shape == Shape::SquaredExponential) {
            const double c = 1.0 / (length * length);
            k = variance * exp(-0.5 * c * r * r);
            f1 = -c * k;
        } else {
            const double a = std::sqrt(5.0) / length;
            const T decay = variance * exp(-a * r);
            k = (1.0 + a * r + a * a * r * r / 3.0) * decay;
            f1 = -(a * a / 3.0) * (1.0 + a * r) * decay;
        }
        total += weights(j) * k - f1 * d.dot(cj.cast<T>());
    }
    return total;
}

/// Full Hessian by forward-over-forward AutoDiff.
inline Eigen::MatrixXd autodiffHessian(
    Shape shape, double variance, double length, const Eigen::MatrixXd& basis,
    const Eigen::VectorXd& anchor, const Eigen::MatrixXd& training,
    const Eigen::VectorXd& weights, const Eigen::VectorXd& x)
{
    const Eigen::Index dof = x.size();
    Eigen::Matrix<Outer, Eigen::Dynamic, 1> seeded(dof);
    for (Eigen::Index i = 0; i < dof; ++i) {
        seeded(i) = Outer(Inner(x(i), dof, i), dof, i);
        for (Eigen::Index j = 0; j < dof; ++j)
            seeded(i).derivatives()(j).derivatives() =
                Eigen::VectorXd::Zero(dof);
    }
    const Outer value = mean<Outer>(shape, variance, length, basis, anchor,
                                    training, weights, seeded);
    Eigen::MatrixXd hessian(dof, dof);
    for (Eigen::Index i = 0; i < dof; ++i)
        for (Eigen::Index j = 0; j < dof; ++j)
            hessian(i, j) = value.derivatives()(i).derivatives()(j);
    return hessian;
}

/// Hessian-vector product by a vector jet over a scalar directional dual.
inline Eigen::VectorXd autodiffHessianVector(
    Shape shape, double variance, double length, const Eigen::MatrixXd& basis,
    const Eigen::VectorXd& anchor, const Eigen::MatrixXd& training,
    const Eigen::VectorXd& weights, const Eigen::VectorXd& x,
    const Eigen::VectorXd& v)
{
    using Direction = Eigen::AutoDiffScalar<Eigen::Matrix<double, 1, 1>>;
    using Jet =
        Eigen::AutoDiffScalar<Eigen::Matrix<Direction, Eigen::Dynamic, 1>>;
    const Eigen::Index dof = x.size();
    Eigen::Matrix<Jet, Eigen::Dynamic, 1> seeded(dof);
    for (Eigen::Index i = 0; i < dof; ++i) {
        Direction value(x(i), Eigen::Matrix<double, 1, 1>::Constant(v(i)));
        seeded(i) = Jet(value, dof, i);
        for (Eigen::Index j = 0; j < dof; ++j)
            seeded(i).derivatives()(j).derivatives().setZero();
    }
    const Jet value = mean<Jet>(shape, variance, length, basis, anchor,
                                training, weights, seeded);
    Eigen::VectorXd action(dof);
    for (Eigen::Index i = 0; i < dof; ++i)
        action(i) = value.derivatives()(i).derivatives()(0);
    return action;
}

}  // namespace radial_mean_reference

#endif  // GPR_TESTS_RADIAL_MEAN_REFERENCE_H_
