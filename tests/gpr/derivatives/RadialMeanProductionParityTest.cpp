// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <random>

#include "gpr/derivatives/RadialMeanDerivatives.h"
#include "gpr/ml/GaussianProcessRegression.h"

namespace {

using gpr::derivatives::MeanDerivativeMethod;

// The HS-SVD dual posterior's Hermite action is the SE radial mean with
// k = sigma^2 exp(-|r|^2): every method of the radial engine must reproduce
// the production contraction J^T H_desc (J V).
TEST(RadialMeanProductionParity, SquaredExponentialMatchesHssvdHermiteAction)
{
    std::mt19937_64 rng(71);
    std::uniform_real_distribution<double> unit(-1.0, 1.0);
    const Eigen::Index n = 9, m = 6, dof = 12;
    gpr::derivatives::RadialMeanExpansion e;
    e.magnitude = 2.3;
    e.centers = Eigen::MatrixXd::NullaryExpr(n, m, [&] { return unit(rng); });
    e.energy_weights =
        Eigen::VectorXd::NullaryExpr(n, [&] { return unit(rng); });
    e.gradient_weights =
        Eigen::MatrixXd::NullaryExpr(n, m, [&] { return 0.5 * unit(rng); });
    const Eigen::VectorXd q =
        Eigen::VectorXd::NullaryExpr(m, [&] { return 0.4 * unit(rng); });
    const Eigen::MatrixXd jacobian =
        Eigen::MatrixXd::NullaryExpr(m, dof, [&] { return unit(rng); });
    const Eigen::VectorXd v =
        Eigen::VectorXd::NullaryExpr(dof, [&] { return unit(rng); });

    Eigen::MatrixXd residuals(n, m);
    Eigen::VectorXd energy_kernel(n), force_kernel(n), force_dots(n);
    double energy_sum = 0.0, force_sum = 0.0;
    for (Eigen::Index i = 0; i < n; ++i) {
        const Eigen::VectorXd r = q - e.centers.row(i).transpose();
        const double k = e.magnitude * std::exp(-r.squaredNorm());
        residuals.row(i) = r.transpose();
        energy_kernel(i) = e.energy_weights(i) * k;
        force_kernel(i) = k;
        force_dots(i) = r.dot(e.gradient_weights.row(i).transpose());
        energy_sum += energy_kernel(i);
        force_sum += k * force_dots(i);
    }
    Eigen::MatrixXd directions(dof, 1);
    directions.col(0) = v;
    const Eigen::VectorXd production = gpr::hssvdHermiteCartesianAction(
        jacobian, residuals, e.gradient_weights, energy_kernel, force_kernel,
        force_dots, energy_sum, force_sum, directions);

    for (const auto method:
         {MeanDerivativeMethod::Analytic, MeanDerivativeMethod::Generated,
          MeanDerivativeMethod::HyperDual, MeanDerivativeMethod::Jet}) {
        Eigen::VectorXd action;
        ASSERT_TRUE(gpr::derivatives::radialMeanCartesianHessianVector(
            e, method, q, jacobian, v, action));
        EXPECT_LE((action - production).cwiseAbs().maxCoeff(),
                  1e-12 * production.cwiseAbs().maxCoeff())
            << static_cast<int>(method);
    }
}

}  // namespace
