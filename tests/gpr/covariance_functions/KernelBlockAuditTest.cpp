// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <cmath>
#include <functional>
#include <memory>
#include <random>
#include <vector>

#include "../../../bench/quantum/PathHessianResidualGP.h"
#include "../../../gpr/auxiliary/InternalCoordinates.h"
#include "../../../gpr/auxiliary/InverseDistanceDescriptor.h"
#include "../../../gpr/bo/StationaryKernel.h"
#include "../../../gpr/covariance_functions/AdditivePairKernel.h"
#include "../../../gpr/covariance_functions/KernelOperator.h"
#include "../../../gpr/covariance_functions/Matern52.h"
#include "../../../gpr/covariance_functions/SexpatCF.h"
#include "../../../gpr/covariance_functions/SpeciesEnvironmentKernel.h"
#include "../../../gpr/covariance_functions/StationaryChartKernel.h"
#include "kernel_block_reference.h"

namespace {

constexpr double kRelative = 1.0e-12;

void expect_relative(double got, double reference, const char* label = "")
{
    const double scale = std::max(std::abs(got), std::abs(reference));
    if (!(scale > 0.0)) {
        EXPECT_EQ(got, reference) << label;
        return;
    }
    EXPECT_LE(std::abs(got - reference) / scale, kRelative)
        << label << " " << got << " vs " << reference;
}

std::shared_ptr<const gpr::geometry::AffineCoordinateChart> chart_of(
    int dimension, const Eigen::MatrixXd& constraints)
{
    return std::make_shared<gpr::geometry::AffineCoordinateChart>(
        Eigen::VectorXd::Zero(dimension), constraints);
}

// Value plus the first two derivatives of one scalar. Arithmetic follows
// the C++ periodized kernel operation for operation, so the second
// component is that expression's phase Hessian, not a finite-difference
// stencil.
struct Dual2 {
    double v = 0.0;
    double d = 0.0;
    double h = 0.0;
};

Dual2 operator+(Dual2 a, Dual2 b)
{
    return {a.v + b.v, a.d + b.d, a.h + b.h};
}
Dual2 operator-(Dual2 a, Dual2 b)
{
    return {a.v - b.v, a.d - b.d, a.h - b.h};
}
Dual2 operator*(Dual2 a, Dual2 b)
{
    return {a.v * b.v, a.d * b.v + a.v * b.d,
            a.h * b.v + 2.0 * a.d * b.d + a.v * b.h};
}
Dual2 operator/(Dual2 a, Dual2 b)
{
    const double inv = 1.0 / b.v;
    const double d = (a.d * b.v - a.v * b.d) * inv * inv;
    const double h =
        (a.h * b.v - a.v * b.h) * inv * inv - 2.0 * b.d * inv * d;
    return {a.v * inv, d, h};
}
Dual2 dual_exp(Dual2 a)
{
    const double e = std::exp(a.v);
    return {e, e * a.d, e * (a.h + a.d * a.d)};
}
Dual2 dual_const(double v)
{
    return {v, 0.0, 0.0};
}
Dual2 dual_var(double v)
{
    return {v, 1.0, 0.0};
}

// The periodized Matérn 3/2 expression in PathHessianResidualGP.h, with
// delta the independent phase separation.
Dual2 periodized_matern32_cpp(Dual2 delta, double length)
{
    const double alpha = std::sqrt(3.0) / length;
    const Dual2 q = dual_exp(dual_const(-alpha));
    const Dual2 one = dual_const(1.0);
    const Dual2 denominator = one - q;
    const Dual2 tail = dual_const(alpha) * q / denominator;
    const Dual2 left = dual_const(alpha) * delta;
    const Dual2 right = dual_const(alpha) * (one - delta);
    const Dual2 numerator =
        dual_exp(Dual2{0.0, 0.0, 0.0} - left) * (one + left + tail) +
        dual_exp(Dual2{0.0, 0.0, 0.0} - right) * (one + right + tail);
    return numerator / (one + q + dual_const(2.0) * tail);
}

// Eighth-order central stencils. The step is large enough that double
// roundoff stays under the 1e-12 comparison and small enough that the
// eighth derivative of these analytic phase kernels does not.
double stencil_first(const std::function<double(double)>& f, double x)
{
    constexpr double step = 1.0e-3;
    constexpr double c1 = 4.0 / 5.0;
    constexpr double c2 = -1.0 / 5.0;
    constexpr double c3 = 4.0 / 105.0;
    constexpr double c4 = -1.0 / 280.0;
    const double sum = c1 * (f(x + step) - f(x - step)) +
                       c2 * (f(x + 2 * step) - f(x - 2 * step)) +
                       c3 * (f(x + 3 * step) - f(x - 3 * step)) +
                       c4 * (f(x + 4 * step) - f(x - 4 * step));
    return sum / step;
}

gpr::AtomsConfiguration two_atom_configuration()
{
    gpr::AtomsConfiguration configuration;
    configuration.atoms_mov.type.resize(1, 2);
    configuration.atoms_mov.type << 0, 0;
    configuration.atomicNrs.resize(1, 2);
    configuration.atomicNrs << 1, 1;
    configuration.atoms_froz_active.type.resize(1, 0);
    configuration.atoms_froz_active.positions.resize(1, 0);
    configuration.pairtype.resize(1, 1);
    configuration.pairtype << 0;
    configuration.n_pt = 1;
    return configuration;
}

Eigen::Vector3d pair_gradient(const Eigen::VectorXd& positions, int first,
                              int second)
{
    const Eigen::Vector3d d =
        positions.segment<3>(3 * first) - positions.segment<3>(3 * second);
    double value = 0.0;
    double gradient[3];
    double hessian[9];
    kernel_block_reference::inverse_distance_feature(d.data(), value, gradient,
                                                     hessian);
    return Eigen::Vector3d(gradient[0], gradient[1], gradient[2]);
}

double pair_value(const Eigen::VectorXd& positions, int first, int second)
{
    const Eigen::Vector3d d =
        positions.segment<3>(3 * first) - positions.segment<3>(3 * second);
    double value = 0.0;
    double gradient[3];
    double hessian[9];
    kernel_block_reference::inverse_distance_feature(d.data(), value, gradient,
                                                     hessian);
    return value;
}

/// Independent assembly of the Sexpat joint block for one length scale.
Eigen::MatrixXd inverse_distance_joint(const Eigen::VectorXd& left,
                                       const Eigen::VectorXd& right,
                                       double magnitude, double length)
{
    const Eigen::Index atoms = left.size() / 3;
    const Eigen::Index dof = 3 * atoms;
    const long double inverse = 1.0L / (static_cast<long double>(length) *
                                        static_cast<long double>(length));
    long double q = 0.0L;
    Eigen::Matrix<long double, Eigen::Dynamic, 1> left_projection =
        Eigen::Matrix<long double, Eigen::Dynamic, 1>::Zero(dof);
    Eigen::Matrix<long double, Eigen::Dynamic, 1> right_projection =
        Eigen::Matrix<long double, Eigen::Dynamic, 1>::Zero(dof);
    Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic> jacobian =
        Eigen::Matrix<long double, Eigen::Dynamic, Eigen::Dynamic>::Zero(dof,
                                                                         dof);
    for (Eigen::Index first = 0; first < atoms; ++first) {
        for (Eigen::Index second = first + 1; second < atoms; ++second) {
            const long double delta =
                static_cast<long double>(pair_value(left, first, second)) -
                static_cast<long double>(pair_value(right, first, second));
            const Eigen::Vector3d g_left = pair_gradient(left, first, second);
            const Eigen::Vector3d g_right = pair_gradient(right, first, second);
            q += inverse * delta * delta;
            const long double weight = inverse * delta;
            for (int c = 0; c < 3; ++c) {
                left_projection(3 * first + c) +=
                    weight * static_cast<long double>(g_left(c));
                left_projection(3 * second + c) -=
                    weight * static_cast<long double>(g_left(c));
                right_projection(3 * first + c) +=
                    weight * static_cast<long double>(g_right(c));
                right_projection(3 * second + c) -=
                    weight * static_cast<long double>(g_right(c));
                for (int e = 0; e < 3; ++e) {
                    const long double cross =
                        inverse * static_cast<long double>(g_left(c)) *
                        static_cast<long double>(g_right(e));
                    jacobian(3 * first + c, 3 * first + e) += cross;
                    jacobian(3 * first + c, 3 * second + e) -= cross;
                    jacobian(3 * second + c, 3 * first + e) -= cross;
                    jacobian(3 * second + c, 3 * second + e) += cross;
                }
            }
        }
    }
    const long double kernel =
        static_cast<long double>(magnitude) * std::exp(-q);
    Eigen::MatrixXd block(dof + 1, dof + 1);
    block(0, 0) = static_cast<double>(kernel);
    for (Eigen::Index a = 0; a < dof; ++a) {
        block(a + 1, 0) = static_cast<double>(-2.0L * kernel * left_projection(a));
        block(0, a + 1) =
            static_cast<double>(2.0L * kernel * right_projection(a));
        for (Eigen::Index b = 0; b < dof; ++b) {
            block(a + 1, b + 1) = static_cast<double>(
                kernel * (2.0L * jacobian(a, b) -
                          4.0L * left_projection(a) * right_projection(b)));
        }
    }
    return block;
}

void expect_matrix_relative(const Eigen::MatrixXd& got,
                            const Eigen::MatrixXd& reference)
{
    ASSERT_EQ(got.rows(), reference.rows());
    ASSERT_EQ(got.cols(), reference.cols());
    for (Eigen::Index j = 0; j < got.cols(); ++j)
        for (Eigen::Index i = 0; i < got.rows(); ++i)
            expect_relative(got(i, j), reference(i, j));
}

}  // namespace

TEST(KernelBlockAudit, SquaredExponentialRadialDerivatives)
{
    std::mt19937 rng(20261113);
    std::uniform_real_distribution<double> variance_draw(0.2, 3.0);
    std::uniform_real_distribution<double> distance_draw(0.0, 4.0);
    for (int sample = 0; sample < 24; ++sample) {
        const double variance = variance_draw(rng);
        const double squared = distance_draw(rng);
        const gpr::bo::SquaredExponential radial(variance);
        expect_relative(radial(squared),
                        kernel_block_reference::se_value(variance, squared));
        expect_relative(
            radial.derivative(squared),
            kernel_block_reference::se_derivative(variance, squared));
        expect_relative(
            radial.secondDerivative(squared),
            kernel_block_reference::se_second_derivative(variance, squared));
    }
}

TEST(KernelBlockAudit, Matern52RadialDerivatives)
{
    std::mt19937 rng(20261113);
    std::uniform_real_distribution<double> variance_draw(0.2, 3.0);
    std::uniform_real_distribution<double> distance_draw(0.0, 4.0);
    for (int sample = 0; sample < 24; ++sample) {
        const double variance = variance_draw(rng);
        const double squared = sample == 0 ? 0.0 : distance_draw(rng);
        const gpr::bo::Matern52 radial(variance);
        expect_relative(
            radial(squared),
            kernel_block_reference::matern52_value(variance, squared));
        expect_relative(
            radial.derivative(squared),
            kernel_block_reference::matern52_derivative(variance, squared));
        expect_relative(radial.secondDerivative(squared),
                        kernel_block_reference::matern52_second_derivative(
                            variance, squared));
    }
}

TEST(KernelBlockAudit, ChartBlocksMatchAtRandomPoints)
{
    const auto identity = chart_of(3, Eigen::MatrixXd(0, 3));
    Eigen::MatrixXd constraint(1, 3);
    constraint << 0.2, -0.7, 0.4;
    const auto constrained = chart_of(3, constraint);
    std::mt19937 rng(7);
    std::uniform_real_distribution<double> draw(-0.8, 0.8);
    std::uniform_real_distribution<double> positive(0.4, 1.8);
    for (const auto& chart: {identity, constrained}) {
        for (int sample = 0; sample < 8; ++sample) {
            const double variance = positive(rng);
            const double length = positive(rng);
            Eigen::MatrixXd left(1, 3);
            Eigen::MatrixXd right(1, 3);
            if (sample == 0) {
                left.setZero();
                right.setZero();
            } else {
                for (int c = 0; c < 3; ++c) {
                    left(0, c) = draw(rng);
                    right(0, c) = draw(rng);
                }
            }
            const Eigen::VectorXd z_left =
                chart->coordinates(left.row(0).transpose());
            const Eigen::VectorXd z_right =
                chart->coordinates(right.row(0).transpose());
            const Eigen::VectorXd delta = z_left - z_right;
            const double radius = delta.norm();
            const double a = 1.0 / (length * length);
            const double s = a * delta.squaredNorm();
            const double kernel =
                variance * std::exp(-0.5 * a * delta.squaredNorm());
            const Eigen::MatrixXd jacobian_left =
                chart->jacobian(left.row(0).transpose());
            const Eigen::MatrixXd jacobian_right =
                chart->jacobian(right.row(0).transpose());
            gpr::ManifoldEnergyForceKernel squared(chart, variance, length);
            const gpr::Matern52 matern(chart, variance, length);
            const gpr::StationaryChartKernel<gpr::bo::SquaredExponential>
                stationary_se(chart, length,
                              gpr::bo::SquaredExponential(variance));
            const gpr::StationaryChartKernel<gpr::bo::Matern52> stationary_matern(
                chart, length, gpr::bo::Matern52(variance));
            const Eigen::Index dimension = chart->anchor().size();
            for (Eigen::Index left_channel = -1; left_channel < dimension;
                 ++left_channel) {
                for (Eigen::Index right_channel = -1; right_channel < dimension;
                     ++right_channel) {
                    const double d_l =
                        left_channel < 0
                            ? 0.0
                            : jacobian_left.col(left_channel).dot(delta);
                    const double d_r =
                        right_channel < 0
                            ? 0.0
                            : jacobian_right.col(right_channel).dot(delta);
                    const double tangent =
                        left_channel < 0 || right_channel < 0
                            ? 0.0
                            : jacobian_left.col(left_channel)
                                  .dot(jacobian_right.col(right_channel));
                    for (int mode = 0; mode < 3; ++mode) {
                        const auto derivative =
                            mode == 0 ? gpr::ManifoldEnergyForceKernel::
                                            Derivative::Value
                            : mode == 1
                                ? gpr::ManifoldEnergyForceKernel::Derivative::
                                      LogLengthScale
                                : gpr::ManifoldEnergyForceKernel::Derivative::
                                      LogLengthScale2;
                        squared.setDerivative(derivative);
                        expect_relative(
                            squared.covarianceBlock(left, right, left_channel,
                                                    right_channel)(0, 0),
                            kernel_block_reference::se_chart_block(
                                mode, left_channel < 0, right_channel < 0,
                                kernel, a, s, d_l, d_r, tangent));
                    }
                    const int kind = left_channel < 0 && right_channel < 0 ? 0
                                     : left_channel < 0                    ? 1
                                     : right_channel < 0                   ? 2
                                                                           : 3;
                    expect_relative(
                        matern.covarianceBlock(left, right, left_channel,
                                               right_channel)(0, 0),
                        kernel_block_reference::matern52_chart_block(
                            variance, length, radius, d_l, d_r, tangent, kind));
                    expect_relative(
                        stationary_se.covarianceBlock(left, right, left_channel,
                                                      right_channel)(0, 0),
                        kernel_block_reference::se_chart_block(
                            0, left_channel < 0, right_channel < 0, kernel, a,
                            s, d_l, d_r, tangent));
                    const double q = delta.squaredNorm() / (length * length);
                    const double rho =
                        kernel_block_reference::matern52_value(variance, q);
                    const double slope =
                        kernel_block_reference::matern52_derivative(variance,
                                                                    q);
                    const double curve =
                        kernel_block_reference::matern52_second_derivative(
                            variance, q);
                    double matern_chart = rho;
                    if (left_channel < 0 && right_channel >= 0)
                        matern_chart = -2.0 * a * d_r * slope;
                    else if (right_channel < 0 && left_channel >= 0)
                        matern_chart = 2.0 * a * d_l * slope;
                    else if (left_channel >= 0 && right_channel >= 0)
                        matern_chart = -4.0 * a * a * d_l * d_r * curve -
                                       2.0 * a * tangent * slope;
                    expect_relative(
                        stationary_matern.covarianceBlock(
                            left, right, left_channel, right_channel)(0, 0),
                        matern_chart);
                }
            }
        }
    }
}

TEST(KernelBlockAudit, PeriodicPhaseKernels)
{
    std::mt19937 rng(11);
    std::uniform_real_distribution<double> phase(0.08, 0.35);
    std::uniform_real_distribution<double> length_draw(0.3, 1.4);
    for (int sample = 0; sample < 12; ++sample) {
        // a > b keeps sin(pi(a-b)) positive, so the chordal absolute value
        // is the identity and d(delta)/da of the periodized separation is 1.
        const double b = phase(rng);
        const double a = b + 0.22;
        const double length = length_draw(rng);
        expect_relative(
            gpr::quantum::bench::periodicHessianKernel(
                a, b, length,
                gpr::quantum::bench::PeriodicHessianKernel::SquaredExponential),
            kernel_block_reference::periodic_se(a, b, length), "periodic se");
        expect_relative(
            gpr::quantum::bench::periodicHessianKernel(
                a, b, length,
                gpr::quantum::bench::PeriodicHessianKernel::Matern32),
            kernel_block_reference::periodic_matern32(a, b, length),
            "periodic matern32");
        const double delta = std::fmod(std::abs(a - b), 1.0);
        expect_relative(
            gpr::quantum::bench::periodicHessianKernel(
                a, b, length,
                gpr::quantum::bench::PeriodicHessianKernel::PeriodizedMatern32),
            kernel_block_reference::periodized_matern32(delta, length),
            "periodized matern32");
        const Dual2 phase = periodized_matern32_cpp(dual_var(delta), length);
        expect_relative(
            phase.v,
            gpr::quantum::bench::periodicHessianKernel(
                a, b, length,
                gpr::quantum::bench::PeriodicHessianKernel::PeriodizedMatern32),
            "periodized dual value");
        expect_relative(
            phase.h, kernel_block_reference::periodized_matern32_d2phase(
                         delta, length),
            "periodized phase hessian");

        const auto se = [&](double phase_a) {
            return gpr::quantum::bench::periodicHessianKernel(
                phase_a, b, length,
                gpr::quantum::bench::PeriodicHessianKernel::SquaredExponential);
        };
        const auto matern = [&](double phase_a) {
            return gpr::quantum::bench::periodicHessianKernel(
                phase_a, b, length,
                gpr::quantum::bench::PeriodicHessianKernel::Matern32);
        };
        // The C++ kernels expose the value. Their phase derivatives are the
        // eighth-order stencil of that value; it reaches 1e-12 for the
        // squared-exponential and chordal Matern 3/2. The periodized second
        // derivative is an identity in the derivation script: a double
        // stencil of this kernel does not reach 1e-12.
        expect_relative(stencil_first(se, a),
                        kernel_block_reference::periodic_se_dphase(a, b, length),
                        "periodic se dphase");
        expect_relative(
            stencil_first(matern, a),
            kernel_block_reference::periodic_matern32_dphase(a, b, length),
            "periodic matern32 dphase");
    }
}

TEST(KernelBlockAudit, InverseDistanceDescriptorAndSexpatPullback)
{
    const auto configuration = two_atom_configuration();
    std::mt19937 rng(19);
    std::uniform_real_distribution<double> coordinate(-0.6, 1.1);
    std::uniform_real_distribution<double> positive(0.35, 1.6);
    for (int sample = 0; sample < 8; ++sample) {
        Eigen::VectorXd left(6);
        Eigen::VectorXd right(6);
        for (int c = 0; c < 6; ++c) {
            left(c) = coordinate(rng);
            right(c) = coordinate(rng);
        }
        left.segment<3>(3) += Eigen::Vector3d(1.2, 0.3, -0.4);
        right.segment<3>(3) += Eigen::Vector3d(0.9, -0.5, 0.6);
        const double magnitude = positive(rng);
        const double length = positive(rng);
        gpr::Coord row(1, 6);
        row.row(0) = left.transpose();
        Eigen::VectorXd phi;
        Eigen::MatrixXd jacobian;
        Eigen::VectorXd direction = Eigen::VectorXd::LinSpaced(6, -0.4, 0.7);
        Eigen::MatrixXd directional;
        gpr::InverseDistanceDescriptor::computeWithJacobianAndDirectionalHessian(
            row, configuration, direction, phi, jacobian, directional);
        ASSERT_EQ(phi.size(), 1);
        const Eigen::Vector3d d = left.head<3>() - left.tail<3>();
        double value = 0.0;
        double gradient[3];
        double hessian[9];
        kernel_block_reference::inverse_distance_feature(d.data(), value,
                                                         gradient, hessian);
        expect_relative(phi(0), value);
        for (int c = 0; c < 3; ++c) {
            expect_relative(jacobian(0, c), gradient[c]);
            expect_relative(jacobian(0, 3 + c), -gradient[c]);
            double hvp = 0.0;
            const Eigen::Vector3d relative =
                direction.head<3>() - direction.tail<3>();
            for (int e = 0; e < 3; ++e)
                hvp += hessian[3 * c + e] * relative(e);
            expect_relative(directional(0, c), hvp);
            expect_relative(directional(0, 3 + c), -hvp);
        }

        gpr::SexpatCF primitive;
        primitive.getLengthScaleRef().resize(1, 1);
        primitive.setLengthScale(length);
        primitive.setMagnSigma2(magnitude);
        primitive.setConfInfo(configuration);
        const gpr::Sexpat kernel(primitive);
        Eigen::MatrixXd left_row(1, 6);
        Eigen::MatrixXd right_row(1, 6);
        left_row.row(0) = left.transpose();
        right_row.row(0) = right.transpose();
        expect_matrix_relative(
            kernel.jointEnergyGradientCrossCovariance(left_row, right_row),
            inverse_distance_joint(left, right, magnitude, length));

        gpr::Coord training(1, 6);
        gpr::Coord query_row(1, 6);
        training.row(0) = right.transpose();
        query_row.row(0) = left.transpose();
        Eigen::VectorXd weights = Eigen::VectorXd::Zero(7);
        weights(0) = 1.0;
        Eigen::VectorXd action;
        ASSERT_TRUE(kernel.meanHessianVector(training, weights, left, direction,
                                             action));
        const double s = 1.0 / (length * length);
        const double delta_u = pair_value(left, 0, 1) - pair_value(right, 0, 1);
        const double q = s * delta_u * delta_u;
        const double k_value =
            kernel_block_reference::inverse_distance_kernel(magnitude, q);
        Eigen::VectorXd dq = Eigen::VectorXd::Zero(6);
        const Eigen::Vector3d g = pair_gradient(left, 0, 1);
        for (int c = 0; c < 3; ++c) {
            dq(c) += 2.0 * s * delta_u * g(c);
            dq(3 + c) -= 2.0 * s * delta_u * g(c);
        }
        Eigen::VectorXd hq = Eigen::VectorXd::Zero(6);
        const Eigen::Vector3d relative =
            direction.head<3>() - direction.tail<3>();
        Eigen::Vector3d hu = Eigen::Vector3d::Zero();
        for (int c = 0; c < 3; ++c)
            for (int e = 0; e < 3; ++e)
                hu(c) += hessian[3 * c + e] * relative(e);
        const double directional_u = g.dot(relative);
        for (int c = 0; c < 3; ++c) {
            const double component =
                2.0 * s * (directional_u * g(c) + delta_u * hu(c));
            hq(c) += component;
            hq(3 + c) -= component;
        }
        const Eigen::VectorXd expected =
            k_value * (dq * dq.dot(direction) - hq);
        for (Eigen::Index c = 0; c < action.size(); ++c)
            expect_relative(action(c), expected(c));
    }
}

TEST(KernelBlockAudit, AdditivePairAndEnvironmentBlocks)
{
    const auto configuration = two_atom_configuration();
    const double length = 0.55;
    const double magnitude = 1.25;
    Eigen::VectorXd lengths(1);
    lengths << length;
    const gpr::AdditivePairKernel kernel(configuration, lengths, magnitude);
    Eigen::VectorXd left(6);
    Eigen::VectorXd right(6);
    left << 0.1, -0.2, 0.3, 1.4, 0.2, -0.1;
    right << -0.2, 0.4, 0.1, 0.7, 1.1, 0.5;
    Eigen::MatrixXd left_row(1, 6);
    Eigen::MatrixXd right_row(1, 6);
    left_row.row(0) = left.transpose();
    right_row.row(0) = right.transpose();
    const double s = 1.0 / (length * length);
    const double delta = pair_value(left, 0, 1) - pair_value(right, 0, 1);
    const double k =
        kernel_block_reference::additive_pair_kernel(magnitude, s, delta);
    const double sd2 = s * delta * delta;
    const Eigen::Vector3d g_left = pair_gradient(left, 0, 1);
    const Eigen::Vector3d g_right = pair_gradient(right, 0, 1);
    Eigen::MatrixXd reference = Eigen::MatrixXd::Zero(7, 7);
    reference(0, 0) = k;
    const double left_coeff = -s * delta * k;
    const double right_coeff = s * delta * k;
    const double product = s * k * (1.0 - sd2);
    for (int c = 0; c < 3; ++c) {
        reference(1 + c, 0) += left_coeff * g_left(c);
        reference(1 + 3 + c, 0) -= left_coeff * g_left(c);
        reference(0, 1 + c) += right_coeff * g_right(c);
        reference(0, 1 + 3 + c) -= right_coeff * g_right(c);
        for (int e = 0; e < 3; ++e) {
            const double entry = product * g_left(c) * g_right(e);
            reference(1 + c, 1 + e) += entry;
            reference(1 + c, 1 + 3 + e) -= entry;
            reference(1 + 3 + c, 1 + e) -= entry;
            reference(1 + 3 + c, 1 + 3 + e) += entry;
        }
    }
    expect_matrix_relative(
        kernel.jointEnergyGradientCrossCovariance(left_row, right_row),
        reference);

    gpr::AtomicEnvironments environments_left;
    gpr::AtomicEnvironments environments_right;
    environments_left.atomic_numbers = {8};
    environments_right.atomic_numbers = {8};
    environments_left.values = Eigen::MatrixXd(1, 2);
    environments_right.values = Eigen::MatrixXd(1, 2);
    environments_left.values << 0.3, -0.2;
    environments_right.values << -0.1, 0.4;
    environments_left.jacobians = {Eigen::MatrixXd(3, 2)};
    environments_right.jacobians = {Eigen::MatrixXd(3, 2)};
    environments_left.jacobians[0] << 0.2, -0.1, 0.0, 0.4, -0.3, 0.5;
    environments_right.jacobians[0] << -0.2, 0.3, 0.1, 0.0, 0.4, -0.6;
    const double env_length = 0.8;
    const double env_magnitude = 1.7;
    const Eigen::VectorXd delta_phi =
        (environments_left.values - environments_right.values).transpose();
    const double env_a = 1.0 / (env_length * env_length);
    const double env_s = env_a * delta_phi.squaredNorm();
    const double env_k = env_magnitude * std::exp(-0.5 * env_s);
    const Eigen::VectorXd d_l =
        environments_left.jacobians[0] * delta_phi;
    const Eigen::VectorXd d_r =
        environments_right.jacobians[0] * delta_phi;
    const Eigen::MatrixXd tangent = environments_left.jacobians[0] *
                                    environments_right.jacobians[0].transpose();
    auto expected_block = [&](bool derivative) {
        const double energy_w = derivative ? env_s : 1.0;
        const double gradient_w = derivative ? env_s - 2.0 : 1.0;
        const double product_w = derivative ? env_s - 4.0 : 1.0;
        Eigen::MatrixXd block(4, 4);
        block(0, 0) = energy_w * env_k;
        block.block(1, 0, 3, 1) = -gradient_w * env_k * env_a * d_l;
        block.block(0, 1, 1, 3) = gradient_w * env_k * env_a * d_r.transpose();
        block.bottomRightCorner(3, 3) =
            env_k * env_a * gradient_w * tangent -
            env_k * env_a * product_w * env_a * d_l * d_r.transpose();
        return block;
    };
    const gpr::SpeciesEnvironmentKernel::LengthScales scales{{8, env_length}};
    expect_matrix_relative(gpr::SpeciesEnvironmentKernel::energyGradientBlock(
                               environments_left, environments_right, scales,
                               env_magnitude, 0),
                           expected_block(false));
    expect_matrix_relative(gpr::SpeciesEnvironmentKernel::energyGradientBlock(
                               environments_left, environments_right, scales,
                               env_magnitude, 8),
                           expected_block(true));
}
