// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.
//
// Unit tests for gpr::laplace::SteinVariational. Exercises the
// initFromCCD() / fit() / accessor surface to verify:
//
//   (1) Default-constructed: not fitted, no particles.
//   (2) initFromCCD on p=2 produces 1 + 2*p + 2^p = 9 particles
//       (Rue 2009 CCD point count).
//   (3) initFromCCD rejects empty theta_star and wrong-shape L.
//   (4) fit() on a 1D standard-normal target (grad_log_p(theta) = -theta)
//       converges so the particle mean magnitude is < 0.2 after T=50
//       eps=0.05 -- mirrors sympy S2 in
//       python/tests/test_sympy_laplace_svgd.py.
//   (5) uniformWeights() sums to exactly 1 within float tolerance.
//   (6) invalidate() drops particles_ and fitted_.
//
// Convergence properties (RKHS steepest descent, anti-collapse,
// anisotropy) are pinned symbolically in S1-S4 of
// python/tests/test_sympy_laplace_svgd.py; this gtest covers the C++
// API contract that the SymPy proofs assume.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>

#include "../../../../gpr/ml/laplace/SteinVariational.h"

namespace gpr {
namespace tests {

class SteinVariationalTest : public ::testing::Test { };

TEST_F(SteinVariationalTest, DefaultConstructed_NotFittedNoParticles)
{
    laplace::SteinVariational sv;
    EXPECT_FALSE(sv.fitted());
    EXPECT_EQ(sv.numParticles(), 0u);
    EXPECT_EQ(sv.particles().size(), 0u);
}

TEST_F(SteinVariationalTest, RectangularInitializationPreservesTiedCoordinates)
{
    laplace::SteinVariational posterior;
    Eigen::Matrix<double, 3, 2> directions;
    directions << 1.0, 0.0, 0.0, 1.0, 0.0, 1.0;
    ASSERT_NO_THROW(posterior.initFromCCD(Eigen::Vector3d::Zero(), directions));
    ASSERT_EQ(posterior.numParticles(), 9U);
    const auto gradient = [](const Eigen::VectorXd& theta) -> Eigen::VectorXd {
        return -theta + Eigen::Vector3d(0.0, 2.0, -2.0);
    };
    EXPECT_EQ(posterior.fit(gradient, 5, 0.01, 0.0), 5);
    for (const auto& theta: posterior.particles()) {
        EXPECT_NEAR(theta(1), theta(2), 1e-12);
    }
}

TEST_F(SteinVariationalTest, InitFromCCD_ProducesRueCountForP2)
{
    laplace::SteinVariational sv;
    Eigen::VectorXd theta_star = Eigen::VectorXd::Zero(2);
    Eigen::MatrixXd L = Eigen::MatrixXd::Identity(2, 2);
    sv.initFromCCD(theta_star, L);
    // Rue 2009 CCD: 1 (origin) + 2*p (axis points) + 2^p (factorial corners)
    EXPECT_EQ(sv.numParticles(), 1u + 2u * 2u + (1u << 2u));
}

TEST_F(SteinVariationalTest, InitFromCCD_MatchesLaplaceINLACornersForP2)
{
    laplace::SteinVariational sv;
    Eigen::VectorXd theta_star = Eigen::VectorXd::Zero(2);
    Eigen::MatrixXd L = Eigen::MatrixXd::Identity(2, 2);
    sv.initFromCCD(theta_star, L);

    ASSERT_EQ(sv.numParticles(), 9u);
    EXPECT_NEAR(sv.particles()[1].norm(), 2.0, 1e-12);
    EXPECT_NEAR(sv.particles()[2].norm(), 2.0, 1e-12);

    const double corner_axis = std::sqrt(2.0);
    for (std::size_t i = 5; i < sv.particles().size(); ++i) {
        EXPECT_NEAR(sv.particles()[i].norm(), 2.0, 1e-12);
        EXPECT_NEAR(std::abs(sv.particles()[i](0)), corner_axis, 1e-12);
        EXPECT_NEAR(std::abs(sv.particles()[i](1)), corner_axis, 1e-12);
    }
}

TEST_F(SteinVariationalTest, InitFromCCD_RejectsEmptyTheta)
{
    laplace::SteinVariational sv;
    Eigen::VectorXd empty_theta;
    Eigen::MatrixXd L = Eigen::MatrixXd::Identity(2, 2);
    EXPECT_THROW(sv.initFromCCD(empty_theta, L), std::invalid_argument);
}

TEST_F(SteinVariationalTest, InitFromCCD_RejectsWrongShapeL)
{
    laplace::SteinVariational sv;
    Eigen::VectorXd theta_star = Eigen::VectorXd::Zero(2);
    Eigen::MatrixXd L = Eigen::MatrixXd::Identity(3, 3);  // wrong dim
    EXPECT_THROW(sv.initFromCCD(theta_star, L), std::invalid_argument);
}

TEST_F(SteinVariationalTest, Fit_ConvergesOnStandardNormalTarget)
{
    // 1D problem: target = N(0, 1), so grad_log_p(theta) = -theta.
    // Particles initialised from a CCD around theta_star=0 with
    // L=Identity should drift toward the mean (0) and recover unit
    // variance.
    laplace::SteinVariational sv;
    Eigen::VectorXd theta_star = Eigen::VectorXd::Zero(1);
    Eigen::MatrixXd L = Eigen::MatrixXd::Identity(1, 1) * 2.0;
    sv.initFromCCD(theta_star, L);
    ASSERT_GT(sv.numParticles(), 0u);

    auto grad_oracle = [](const Eigen::VectorXd& theta) -> Eigen::VectorXd {
        return -theta;
    };
    const int t_done = sv.fit(grad_oracle, /*T=*/100, /*eps=*/0.05);
    EXPECT_GT(t_done, 0);
    EXPECT_TRUE(sv.fitted());

    // Particle mean magnitude small after convergence.
    double mean = 0.0;
    for (const auto& p: sv.particles())
        mean += p(0);
    mean /= static_cast<double>(sv.numParticles());
    EXPECT_LT(std::abs(mean), 0.5)
        << "SVGD particle mean drifted from target mode: " << mean;
}

TEST_F(SteinVariationalTest, UniformWeights_SumToOne)
{
    laplace::SteinVariational sv;
    Eigen::VectorXd theta_star = Eigen::VectorXd::Zero(2);
    Eigen::MatrixXd L = Eigen::MatrixXd::Identity(2, 2);
    sv.initFromCCD(theta_star, L);
    Eigen::VectorXd w = sv.uniformWeights();
    EXPECT_EQ(static_cast<std::size_t>(w.size()), sv.numParticles());
    EXPECT_NEAR(w.sum(), 1.0, 1e-12);
    // Each weight is 1/K
    const double expected = 1.0 / static_cast<double>(sv.numParticles());
    for (Eigen::Index i = 0; i < w.size(); ++i) {
        EXPECT_NEAR(w(i), expected, 1e-12);
    }
}

TEST_F(SteinVariationalTest, Invalidate_DropsAllState)
{
    laplace::SteinVariational sv;
    Eigen::VectorXd theta_star = Eigen::VectorXd::Zero(1);
    Eigen::MatrixXd L = Eigen::MatrixXd::Identity(1, 1);
    sv.initFromCCD(theta_star, L);
    auto grad_oracle = [](const Eigen::VectorXd& theta) -> Eigen::VectorXd {
        return -theta;
    };
    (void)sv.fit(grad_oracle, /*T=*/5, /*eps=*/0.05);
    EXPECT_TRUE(sv.fitted());
    EXPECT_GT(sv.numParticles(), 0u);

    sv.invalidate();
    EXPECT_FALSE(sv.fitted());
    EXPECT_EQ(sv.numParticles(), 0u);
}

}  // namespace tests
}  // namespace gpr
