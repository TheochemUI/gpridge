// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#ifndef TESTS_GPR_BO_FREE_ENERGY_TEST_DATA_H_
#define TESTS_GPR_BO_FREE_ENERGY_TEST_DATA_H_

#include <Eigen/Dense>
#include <cmath>
#include <functional>
#include <vector>

#include "gpr/bo/FreeEnergySurrogate.h"

namespace fes_test {

/// F(s) = (s^2 - 1)^2: minima at s = +-1, barrier 1 at s = 0.
inline double quartic(double s)
{
    return (s * s - 1.0) * (s * s - 1.0);
}
inline double quarticSlope(double s)
{
    return 4.0 * s * (s * s - 1.0);
}

/// F(x, y) = (x^2 - 1)^2 + 2 y^2: minima at (+-1, 0), saddle at the origin
/// with Hessians diag(8, 4) and diag(-4, 4).
inline double well(const Eigen::VectorXd& p)
{
    return quartic(p[0]) + 2.0 * p[1] * p[1];
}
inline Eigen::VectorXd wellGradient(const Eigen::VectorXd& p)
{
    return Eigen::Vector2d(quarticSlope(p[0]), 4.0 * p[1]);
}

inline Eigen::MatrixXd linspace(double lower, double upper, int count)
{
    return Eigen::VectorXd::LinSpaced(count, lower, upper);
}

inline Eigen::MatrixXd grid2(double x_lower, double x_upper, int nx,
                             double y_lower, double y_upper, int ny)
{
    Eigen::MatrixXd points(nx * ny, 2);
    const Eigen::VectorXd xs = Eigen::VectorXd::LinSpaced(nx, x_lower, x_upper);
    const Eigen::VectorXd ys = Eigen::VectorXd::LinSpaced(ny, y_lower, y_upper);
    int row = 0;
    for (int i = 0; i < nx; ++i) {
        for (int j = 0; j < ny; ++j) {
            points(row, 0) = xs[i];
            points(row, 1) = ys[j];
            ++row;
        }
    }
    return points;
}

/// Observations of value (and, when gradient_noise >= 0, gradient) at each
/// row of points.
inline gpr::bo::FreeEnergyObservations observe(
    const Eigen::MatrixXd& points,
    const std::function<double(const Eigen::VectorXd&)>& value,
    const std::function<Eigen::VectorXd(const Eigen::VectorXd&)>& gradient,
    double value_noise, double gradient_noise)
{
    gpr::bo::FreeEnergyObservations out;
    const Eigen::Index n = points.rows();
    out.points = points;
    out.values.resize(n);
    out.value_noise = Eigen::VectorXd::Constant(n, value_noise);
    for (Eigen::Index i = 0; i < n; ++i) {
        out.values[i] = value(points.row(i).transpose());
    }
    if (gradient_noise >= 0.0) {
        out.gradients.resize(n, points.cols());
        out.gradient_noise =
            Eigen::MatrixXd::Constant(n, points.cols(), gradient_noise);
        out.gradient_present.assign(static_cast<std::size_t>(n), true);
        for (Eigen::Index i = 0; i < n; ++i) {
            out.gradients.row(i) =
                gradient(points.row(i).transpose()).transpose();
        }
    }
    return out;
}

inline gpr::bo::FreeEnergyObservations observeQuartic(
    const Eigen::MatrixXd& points, double value_noise, double gradient_noise)
{
    return observe(
        points, [](const Eigen::VectorXd& p) { return quartic(p[0]); },
        [](const Eigen::VectorXd& p) {
            return Eigen::VectorXd::Constant(1, quarticSlope(p[0]));
        },
        value_noise, gradient_noise);
}

inline gpr::bo::FreeEnergyObservations observeWell(
    const Eigen::MatrixXd& points, double value_noise, double gradient_noise)
{
    return observe(points, well, wellGradient, value_noise, gradient_noise);
}

/// Probabilists' Hermite polynomial He_n(u).
inline long double hermite(int order, long double u)
{
    long double previous = 1.0L;
    if (order == 0) return previous;
    long double current = u;
    for (int n = 1; n < order; ++n) {
        const long double next = u * current - n * previous;
        previous = current;
        current = next;
    }
    return current;
}

/// Closed-form mixed partial of s2 prod_k exp(-(x_k - y_k)^2 / 2 l_k^2):
/// with u = (x - y) / l, d/dx = (1/l) d/du, d/dy = -(1/l) d/du and
/// d^n/du^n exp(-u^2/2) = (-1)^n He_n(u) exp(-u^2/2).
inline long double hermiteCovariance(const std::vector<int>& left_axes,
                                     const Eigen::VectorXd& x,
                                     const std::vector<int>& right_axes,
                                     const Eigen::VectorXd& y,
                                     const Eigen::VectorXd& lengthscales,
                                     double signal_variance)
{
    long double result = signal_variance;
    for (Eigen::Index k = 0; k < x.size(); ++k) {
        int a = 0;
        int b = 0;
        for (const int axis: left_axes)
            a += axis == k ? 1 : 0;
        for (const int axis: right_axes)
            b += axis == k ? 1 : 0;
        const long double l = lengthscales[k];
        const long double u = (static_cast<long double>(x[k]) - y[k]) / l;
        const int n = a + b;
        const long double sign = ((b + n) % 2 == 0) ? 1.0L : -1.0L;
        result *= sign * std::pow(l, -static_cast<long double>(n)) *
                  hermite(n, u) * std::exp(-0.5L * u * u);
    }
    return result;
}

}  // namespace fes_test

#endif  // TESTS_GPR_BO_FREE_ENERGY_TEST_DATA_H_
