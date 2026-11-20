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

Eigen::MatrixXd nearDuplicateHigh()
{
    Eigen::MatrixXd x_high(4, 1);
    x_high << 0.0, 0.9, 0.9 + 1e-9, 1.8;
    return x_high;
}

void setNearDuplicateData(gpr::KennedyOHaganModel& model)
{
    Eigen::MatrixXd x_low(5, 1);
    x_low << 0.0, 0.45, 0.9, 1.35, 1.8;
    const Eigen::VectorXd e_low =
        (0.4 * x_low.array().sin() - 0.1 * x_low.array().square()).matrix();
    const Eigen::MatrixXd x_high = nearDuplicateHigh();
    const Eigen::VectorXd e_high =
        (0.7 * x_high.array().sin() + 0.05 * x_high.array().square()).matrix();
    model.setScalarData(x_low, e_low, x_high, e_high);
}

}  // namespace

// Near-duplicate high-fidelity samples make the joint covariance positive
// definite only beyond double precision: a bare Cholesky reports a
// numerical issue and the pre-rescue NLML returned inf, which destroyed
// every finite-difference gradient in hyperparameter optimization.
// factorWithEscalation must recover a usable factorization and keep the
// NLML finite across the whole finite-difference stencil.
TEST(JitterRescue, NearDuplicateHighFidelityNlmlStaysFiniteAcrossFdStencil)
{
    gpr::KennedyOHaganConfig config;
    config.low_kernel = gpr::KohKernelFamily::SquaredExponential;
    config.discrepancy_kernel = gpr::KohKernelFamily::SquaredExponential;
    config.ard = false;
    config.learn_rho = true;
    config.learn_noise = true;

    gpr::KennedyOHaganModel model(config);
    setNearDuplicateData(model);

    Eigen::VectorXd theta = model.packParameters();
    // Drive the high-fidelity noise to 1e-18: with the near-duplicate pair
    // the covariance's smallest pivot rounds to zero.
    theta[theta.size() - 1] = std::log(1e-18);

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
        << "jitter escalation failed: NLML is not finite";
    ASSERT_EQ(analytic.size(), theta.size());
    ASSERT_TRUE(analytic.allFinite());

    // Every point a central finite-difference gradient touches must stay
    // finite; pre-rescue each of these returned inf.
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

// At the default noise budget the same data factorizes without escalation;
// pin the analytic gradient against central finite differences there so the
// rescue path is isolated to the test above.
TEST(JitterRescue, DefaultNoiseNlmlGradientMatchesFiniteDifference)
{
    gpr::KennedyOHaganConfig config;
    config.learn_rho = true;
    config.learn_noise = true;

    gpr::KennedyOHaganModel model(config);
    setNearDuplicateData(model);

    const Eigen::VectorXd theta = model.packParameters();
    Eigen::VectorXd analytic;
    const double nlml = model.negativeLogMarginalLikelihood(theta, &analytic);
    ASSERT_TRUE(std::isfinite(nlml));
    ASSERT_TRUE(analytic.allFinite());

    double max_rel_err = 0.0;
    for (Eigen::Index i = 0; i < theta.size(); ++i) {
        const double h = std::cbrt(std::numeric_limits<double>::epsilon()) *
                         std::max(1.0, std::abs(theta[i]));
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
        const double fine = central_fd(h);
        const double coarse = central_fd(2.0 * h);
        // Truncation-aware tolerance: the h and 2h estimates bracket the
        // remaining O(h^2) error, with a safety factor on the extrapolation.
        const double tolerance =
            4.0 * std::abs(fine - coarse) +
            std::sqrt(std::numeric_limits<double>::epsilon()) *
                std::max({1.0, std::abs(fine), std::abs(coarse)});
        EXPECT_NEAR(analytic[i], fine, tolerance) << "gradient component " << i;
        const double scale = std::max({1.0, std::abs(fine), std::abs(coarse)});
        max_rel_err =
            std::max(max_rel_err, std::abs(analytic[i] - fine) / scale);
    }
    EXPECT_LT(max_rel_err, 1e-3);
}
