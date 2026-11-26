// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// Independent posterior mean of the inverse-distance squared-exponential
// kernel k = sf2 exp(-sum_p (1/r_p - 1/r'_p)^2 / l^2) with energy and
// gradient data, every atom moving and one pair type. It is written for any
// scalar type, so nested Eigen AutoDiff can differentiate it; it does not
// include the Sexpat kernel.

#ifndef GPR_TESTS_INVERSE_DISTANCE_MEAN_REFERENCE_H_
#define GPR_TESTS_INVERSE_DISTANCE_MEAN_REFERENCE_H_

#include <Eigen/Dense>
#include <cmath>
#include <unsupported/Eigen/AutoDiff>

namespace inverse_distance_mean_reference {

using Inner = Eigen::AutoDiffScalar<Eigen::VectorXd>;
using Outer = Eigen::AutoDiffScalar<Eigen::Matrix<Inner, Eigen::Dynamic, 1>>;

/// weights = [E (n); G channel d at (d + 1) n + j], as the GP stores them.
template <typename T>
T mean(const Eigen::MatrixXd& training, const Eigen::VectorXd& weights,
       double variance, double length,
       const Eigen::Matrix<T, Eigen::Dynamic, 1>& x)
{
    using std::exp;
    using std::sqrt;
    const Eigen::Index n = training.rows(), atoms = training.cols() / 3;
    const double inverse = 1.0 / (length * length);
    T total = T(0.0);
    for (Eigen::Index j = 0; j < n; ++j) {
        T distance = T(0.0), scalar = T(weights(j));
        for (Eigen::Index a = 0; a < atoms; ++a) {
            for (Eigen::Index b = a + 1; b < atoms; ++b) {
                const Eigen::Vector3d train =
                    training.row(j).segment<3>(3 * a).transpose() -
                    training.row(j).segment<3>(3 * b).transpose();
                const double r = train.norm();
                const Eigen::Vector3d slope = -train / (r * r * r);
                double contraction = 0.0;
                for (Eigen::Index d = 0; d < 3; ++d)
                    contraction +=
                        slope(d) * (weights((3 * a + d + 1) * n + j) -
                                    weights((3 * b + d + 1) * n + j));
                const Eigen::Matrix<T, 3, 1> query =
                    x.template segment<3>(3 * a) - x.template segment<3>(3 * b);
                const T delta = 1.0 / sqrt(query.squaredNorm()) - 1.0 / r;
                distance += inverse * delta * delta;
                scalar += 2.0 * inverse * delta * contraction;
            }
        }
        total += variance * exp(-distance) * scalar;
    }
    return total;
}

/// Full Hessian by forward-over-forward AutoDiff.
inline Eigen::MatrixXd autodiffHessian(const Eigen::MatrixXd& training,
                                       const Eigen::VectorXd& weights,
                                       double variance, double length,
                                       const Eigen::VectorXd& x)
{
    const Eigen::Index dof = x.size();
    Eigen::Matrix<Outer, Eigen::Dynamic, 1> seeded(dof);
    for (Eigen::Index i = 0; i < dof; ++i) {
        seeded(i) = Outer(Inner(x(i), dof, i), dof, i);
        for (Eigen::Index j = 0; j < dof; ++j)
            seeded(i).derivatives()(j).derivatives() =
                Eigen::VectorXd::Zero(dof);
    }
    const Outer value =
        mean<Outer>(training, weights, variance, length, seeded);
    Eigen::MatrixXd hessian(dof, dof);
    for (Eigen::Index i = 0; i < dof; ++i)
        for (Eigen::Index j = 0; j < dof; ++j)
            hessian(i, j) = value.derivatives()(i).derivatives()(j);
    return hessian;
}

/// Hessian-vector product by a vector jet over a scalar directional dual.
inline Eigen::VectorXd autodiffHessianVector(const Eigen::MatrixXd& training,
                                             const Eigen::VectorXd& weights,
                                             double variance, double length,
                                             const Eigen::VectorXd& x,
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
    const Jet value = mean<Jet>(training, weights, variance, length, seeded);
    Eigen::VectorXd action(dof);
    for (Eigen::Index i = 0; i < dof; ++i)
        action(i) = value.derivatives()(i).derivatives()(0);
    return action;
}

}  // namespace inverse_distance_mean_reference

#endif  // GPR_TESTS_INVERSE_DISTANCE_MEAN_REFERENCE_H_
