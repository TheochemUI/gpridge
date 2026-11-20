// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>

#include "gpr/prior/PriorAlgebra.h"

namespace {

// Squared-exponential covariance of scalar inputs, matching the radial
// kernel KennedyOHaganModel assembles for 1-D data.
Eigen::MatrixXd seCovariance(const Eigen::MatrixXd& x, double variance,
                             double lengthscale)
{
    const Eigen::Index n = x.rows();
    Eigen::MatrixXd k(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            const double r = (x(i, 0) - x(j, 0)) / lengthscale;
            k(i, j) = variance * std::exp(-0.5 * r * r);
        }
    }
    return k;
}

Eigen::MatrixXd nearDuplicateHigh(double gap = 1e-9)
{
    Eigen::MatrixXd x_high(4, 1);
    x_high << 0.0, 0.9, 0.9 + gap, 1.8;
    return x_high;
}

void setNearDuplicateData(gpr::KennedyOHaganModel& model, double gap = 1e-9)
{
    Eigen::MatrixXd x_low(5, 1);
    x_low << 0.0, 0.45, 0.9, 1.35, 1.8;
    const Eigen::VectorXd e_low =
        (0.4 * x_low.array().sin() - 0.1 * x_low.array().square()).matrix();
    const Eigen::MatrixXd x_high = nearDuplicateHigh(gap);
    const Eigen::VectorXd e_high =
        (0.7 * x_high.array().sin() + 0.05 * x_high.array().square()).matrix();
    model.setScalarData(x_low, e_low, x_high, e_high);
}

// Compares the analytic NLML gradient with Richardson-extrapolated central
// differences. The step is 1e-3 in log space: a covariance with condition
// number near 1e10 carries NLML rounding noise near eps * 1e10, so the usual
// cbrt(eps) step would amplify that noise into the quotient, while the
// extrapolation leaves an O(h^4) truncation error.
void expectGradientMatchesFiniteDifference(gpr::KennedyOHaganModel& model,
                                           const Eigen::VectorXd& theta)
{
    Eigen::VectorXd analytic;
    const double nlml = model.negativeLogMarginalLikelihood(theta, &analytic);
    ASSERT_TRUE(std::isfinite(nlml));
    ASSERT_EQ(analytic.size(), theta.size());
    ASSERT_TRUE(analytic.allFinite());

    for (Eigen::Index i = 0; i < theta.size(); ++i) {
        const double h = 1e-3 * std::max(1.0, std::abs(theta[i]));
        auto central_fd = [&](double step) {
            Eigen::VectorXd plus = theta;
            Eigen::VectorXd minus = theta;
            plus[i] += step;
            minus[i] -= step;
            const double f_plus =
                model.negativeLogMarginalLikelihood(plus, nullptr);
            const double f_minus =
                model.negativeLogMarginalLikelihood(minus, nullptr);
            EXPECT_TRUE(std::isfinite(f_plus));
            EXPECT_TRUE(std::isfinite(f_minus));
            return (f_plus - f_minus) / (2.0 * step);
        };
        auto richardson = [&](double step) {
            return (4.0 * central_fd(0.5 * step) - central_fd(step)) / 3.0;
        };
        const double fine = richardson(h);
        const double coarse = richardson(2.0 * h);
        const double scale = std::max({1.0, std::abs(fine), std::abs(coarse)});
        // The h and 2h estimates bracket the remaining truncation error.
        const double tolerance = 4.0 * std::abs(fine - coarse) + 1e-6 * scale;
        EXPECT_NEAR(analytic[i], fine, tolerance) << "gradient component " << i;
    }
}

Eigen::VectorXd nearSingularTheta(const gpr::KennedyOHaganModel& model)
{
    Eigen::VectorXd theta = model.packParameters();
    // Drive the high-fidelity noise to 1e-18: with the near-duplicate pair
    // the covariance's smallest pivot rounds to zero.
    theta[theta.size() - 1] = std::log(1e-18);
    return theta;
}

gpr::KennedyOHaganConfig nearSingularConfig()
{
    gpr::KennedyOHaganConfig config;
    config.low_kernel = gpr::KohKernelFamily::SquaredExponential;
    config.discrepancy_kernel = gpr::KohKernelFamily::SquaredExponential;
    config.ard = false;
    config.learn_rho = true;
    config.learn_noise = true;
    return config;
}

}  // namespace

// Near-duplicate high-fidelity samples make the joint covariance positive
// definite only beyond double precision: a bare Cholesky reports a
// numerical issue and an unfloored NLML returns inf, which destroys every
// finite-difference gradient in hyperparameter optimization. The relative
// diagonal floor must keep the NLML finite across the whole stencil.
TEST(JitterRescue, NearDuplicateHighFidelityNlmlStaysFiniteAcrossFdStencil)
{
    gpr::KennedyOHaganModel model(nearSingularConfig());
    setNearDuplicateData(model);
    const Eigen::VectorXd theta = nearSingularTheta(model);

    // Guard the fixture: the discrepancy block alone must defeat a bare
    // Cholesky at this noise level, otherwise the test proves nothing.
    const double disc_var = std::exp(theta[3]);
    const double disc_len = std::exp(theta[4]);
    Eigen::MatrixXd k_disc =
        seCovariance(nearDuplicateHigh(), disc_var, disc_len);
    k_disc.diagonal().array() += 1e-18;
    Eigen::LLT<Eigen::MatrixXd> bare(k_disc);
    ASSERT_EQ(bare.info(), Eigen::NumericalIssue)
        << "fixture lost its near-singularity; tighten the duplicate gap";

    Eigen::VectorXd analytic;
    const double nlml = model.negativeLogMarginalLikelihood(theta, &analytic);
    ASSERT_TRUE(std::isfinite(nlml))
        << "diagonal floor failed: NLML is not finite";
    ASSERT_EQ(analytic.size(), theta.size());
    ASSERT_TRUE(analytic.allFinite());

    // Every point a central finite-difference gradient touches must stay
    // finite; without the floor each of these returned inf.
    const double h = 1e-6;
    for (Eigen::Index i = 0; i < theta.size(); ++i) {
        Eigen::VectorXd plus = theta;
        Eigen::VectorXd minus = theta;
        plus[i] += h;
        minus[i] -= h;
        EXPECT_TRUE(
            std::isfinite(model.negativeLogMarginalLikelihood(plus, nullptr)))
            << "NLML not finite at theta + h (component " << i << ")";
        EXPECT_TRUE(
            std::isfinite(model.negativeLogMarginalLikelihood(minus, nullptr)))
            << "NLML not finite at theta - h (component " << i << ")";
    }

    // The fit path factorizes the same near-singular matrix; it must also
    // survive.
    model.unpackParameters(theta);
    EXPECT_TRUE(model.fit());
}

// The diagonal floor depends on the hyperparameters, so its derivative is
// part of the gradient. With a high-fidelity noise variance of 1e-18 the
// floor sets the smallest pivots once the duplicate gap drops below about
// 1e-5, and at 1e-9 the unfloored block is singular in double precision.
// Dropping the floor derivative fails this test at every gap.
TEST(JitterRescue, NearSingularNlmlGradientMatchesFiniteDifference)
{
    gpr::KennedyOHaganConfig config = nearSingularConfig();
    config.learn_noise = false;
    config.high_noise_variance = 1e-18;
    for (const double gap: {1e-3, 1e-4, 1e-5, 1e-6, 1e-7, 1e-9}) {
        gpr::KennedyOHaganModel model(config);
        setNearDuplicateData(model, gap);
        SCOPED_TRACE(gap);
        expectGradientMatchesFiniteDifference(model, model.packParameters());
    }
}

TEST(JitterRescue, DefaultNoiseNlmlGradientMatchesFiniteDifference)
{
    gpr::KennedyOHaganConfig config;
    config.learn_rho = true;
    config.learn_noise = true;

    gpr::KennedyOHaganModel model(config);
    setNearDuplicateData(model);
    expectGradientMatchesFiniteDifference(model, model.packParameters());
}
