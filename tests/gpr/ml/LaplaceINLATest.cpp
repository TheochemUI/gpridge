// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <cmath>
#include <limits>
#include <vector>

#include "../../../backend/Macros.h"
#include "../../../gpr/ml/BayesianModelAveraging.h"
#include "../../../gpr/ml/FactorizedLikelihood.h"
#include "../../../gpr/ml/LaplaceINLA.h"
#include "../../../gpr/ml/gp/Helpers.h"

namespace gpr {
namespace tests {

TEST(ObservedInformationTest, AveragesBothOriginalTriangles)
{
    Eigen::MatrixXd information(3, 3);
    information << 2.0, 4.0, -3.0, 2.0, 5.0, 10.0, 0.0, 2.0, 9.0;
    Eigen::Matrix3d expected;
    expected << 2.0, 3.0, -1.5, 3.0, 5.0, 6.0, -1.5, 6.0, 9.0;

    ASSERT_TRUE(gpr::detail::symmetrizeObservedInformation(information));
    EXPECT_EQ(information, expected);
}

class LaplaceINLATest : public ::testing::Test {
protected:
    Eigen::Vector3d y;
    Eigen::Vector3d x;

    void SetUp() override
    {
        x << 0.0, 1.0, 3.0;
        y << 1.0, -0.5, 0.3;
    }

    // Raw-theta builder for LaplaceINLA. Contract: theta = (log_ls, log_noise)
    // in natural log; kernel is computed from exp(log_ls) only (noise is
    // added to K_XX in LaplaceINLA::predict).
    gpr::LaplaceINLA::KernelBuilder makeBuilder()
    {
        return [this](const Eigen::VectorXd& theta)
                   -> std::tuple<gpr::EigenMatrix, gpr::EigenMatrix,
                                 Eigen::VectorXd> {
            const double ls = std::exp(theta(0));
            const int n = 3;
            gpr::EigenMatrix K(n, n);
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    const double d = (x[i] - x[j]);
                    K(i, j) = std::exp(-0.5 * d * d / (ls * ls));
                }
            }
            return {K, K, Eigen::VectorXd::Ones(n)};
        };
    }

    // Separate BMA-flavoured builder that takes (ls_linear, noise_linear).
    // No silent coercion between the two conventions; the test holds both
    // classes' API surfaces side-by-side without cross-contamination.
    gpr::BayesianModelAveraging::KernelBuilder makeBmaBuilder()
    {
        return [this](double ls, double noise)
                   -> std::tuple<gpr::EigenMatrix, gpr::EigenMatrix,
                                 Eigen::VectorXd> {
            (void)noise;
            const int n = 3;
            gpr::EigenMatrix K(n, n);
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    const double d = (x[i] - x[j]);
                    K(i, j) = std::exp(-0.5 * d * d / (ls * ls));
                }
            }
            return {K, K, Eigen::VectorXd::Ones(n)};
        };
    }
};

TEST_F(LaplaceINLATest, GridSizeMatchesCCDFormulaForP2)
{
    // p = 2, Rue default f0 = sqrt(p+2) = 2. Expect 1 + 2p + 2^p = 9 points.
    gpr::LaplaceINLA inla;
    inla.setTheta0(Eigen::Vector2d(0.0, -5.0));  // (log_ls, log_noise)
    Eigen::Matrix2d H;
    H << 2.0, 0.1, 0.1, 3.0;
    inla.setHessian(H);
    inla.buildGrid();

    EXPECT_EQ(inla.nGridPoints(), 9);
    EXPECT_EQ(inla.p(), 2);
}

TEST_F(LaplaceINLATest, ReducedGridPreservesConstraintsAndGaussianMoments)
{
    Eigen::Matrix<double, 4, 2> directions;
    directions << 1.0, 0.0, 0.0, 1.0, 0.0, 1.0, 0.0, 1.0;
    Eigen::Matrix2d precision;
    precision << 3.0, 0.5, 0.5, 2.0;
    const Eigen::Vector4d anchor = directions * Eigen::Vector2d(0.2, -0.4);
    gpr::LaplaceINLA posterior;
    posterior.setTheta0(anchor);
    posterior.setHessian(precision, directions);
    posterior.buildGrid(-1.0, false);
    ASSERT_EQ(posterior.nGridPoints(), 5);
    ASSERT_EQ(posterior.lScale().rows(), 4);
    ASSERT_EQ(posterior.lScale().cols(), 2);
    Eigen::Vector4d mean = Eigen::Vector4d::Zero();
    Eigen::Matrix4d covariance = Eigen::Matrix4d::Zero();
    for (int k = 0; k < posterior.nGridPoints(); ++k) {
        const auto& theta = posterior.gridPoints()[k];
        EXPECT_DOUBLE_EQ(theta(1), theta(2));
        EXPECT_DOUBLE_EQ(theta(2), theta(3));
        mean += posterior.gridWeights()(k) * theta;
        const Eigen::Vector4d delta = theta - anchor;
        covariance += posterior.gridWeights()(k) * delta * delta.transpose();
        const Eigen::Vector2d reduced(delta(0), delta(1));
        EXPECT_NEAR(delta.dot(posterior.precisionMatrix() * delta),
                    reduced.dot(precision * reduced), 1e-12);
    }
    EXPECT_TRUE(mean.isApprox(anchor, 1e-12));
    const Eigen::Matrix4d expected =
        directions * precision.inverse() * directions.transpose();
    EXPECT_TRUE(covariance.isApprox(expected, 1e-12));
    EXPECT_TRUE(posterior.hessianInverse().isApprox(expected, 1e-12));
}

TEST_F(LaplaceINLATest, GridWeightsSumToOneAndMatchRueMoments)
{
    // test_ccd_grid_moments_p2 in python/tests/test_sympy_laplace.py
    // validates sum w_k = 1, sum w_k z_k = 0, sum w_k z_k z_k^T = I
    // symbolically. Confirm the C++ grid weights hit the same moments.
    gpr::LaplaceINLA inla;
    inla.setTheta0(Eigen::Vector2d(0.0, -5.0));
    Eigen::Matrix2d H =
        Eigen::Matrix2d::Identity();  // isotropic => z = theta - theta*
    inla.setHessian(H);
    inla.buildGrid();

    const Eigen::VectorXd& w = inla.gridWeights();
    EXPECT_NEAR(w.sum(), 1.0, 1e-12);

    Eigen::Vector2d first_moment = Eigen::Vector2d::Zero();
    Eigen::Matrix2d second_moment = Eigen::Matrix2d::Zero();
    for (int k = 0; k < inla.nGridPoints(); ++k) {
        // Isotropic H so z_k = theta_k - theta*.
        Eigen::Vector2d z = inla.gridPoints()[k] - Eigen::Vector2d(0.0, -5.0);
        first_moment += w(k) * z;
        second_moment += w(k) * z * z.transpose();
    }
    EXPECT_NEAR(first_moment.norm(), 0.0, 1e-10);
    EXPECT_NEAR((second_moment - Eigen::Matrix2d::Identity()).norm(), 0.0,
                1e-10);
}

TEST_F(LaplaceINLATest, AxialGridPreservesTheGaussianCovariance)
{
    for (const int dimension: {1, 2, 4, 16}) {
        SCOPED_TRACE(dimension);
        const Eigen::VectorXd center =
            Eigen::VectorXd::LinSpaced(dimension, -0.4, 0.6);
        Eigen::MatrixXd precision =
            Eigen::MatrixXd::Identity(dimension, dimension);
        for (int i = 0; i < dimension; ++i)
            precision(i, i) = i + 1.0;
        if (dimension > 1)
            precision(0, dimension - 1) = precision(dimension - 1, 0) = 0.25;
        LaplaceINLA posterior;
        posterior.setTheta0(center);
        posterior.setHessian(precision);
        posterior.buildGrid(-1.0, false);
        ASSERT_EQ(posterior.nGridPoints(), 1 + 2 * dimension);
        Eigen::VectorXd mean = Eigen::VectorXd::Zero(dimension);
        Eigen::MatrixXd covariance =
            Eigen::MatrixXd::Zero(dimension, dimension);
        for (int k = 0; k < posterior.nGridPoints(); ++k) {
            const Eigen::VectorXd delta = posterior.gridPoints()[k] - center;
            mean.noalias() += posterior.gridWeights()(k) * delta;
            covariance.noalias() +=
                posterior.gridWeights()(k) * delta * delta.transpose();
        }
        EXPECT_NEAR(posterior.gridWeights().sum(), 1.0, 1e-12);
        EXPECT_NEAR(mean.norm(), 0.0, 1e-12);
        EXPECT_NEAR((covariance - posterior.hessianInverse()).norm(), 0.0,
                    1e-10);
    }
}

TEST_F(LaplaceINLATest,
       OneParameterGridPreservesVarianceWithoutCornerDuplicates)
{
    LaplaceINLA posterior;
    posterior.setTheta0(Eigen::VectorXd::Constant(1, 0.0));
    posterior.setHessian(Eigen::MatrixXd::Identity(1, 1));
    posterior.buildGrid();
    ASSERT_EQ(posterior.nGridPoints(), 3);
    double second_moment = 0.0;
    for (int k = 0; k < posterior.nGridPoints(); ++k)
        second_moment += posterior.gridWeights()(k) *
                         posterior.gridPoints()[k].squaredNorm();
    EXPECT_NEAR(second_moment, 1.0, 1e-12);
}

TEST_F(LaplaceINLATest, FinalWeightsSumToOneAfterFit)
{
    gpr::LaplaceINLA inla;
    // Use realistic-ish hyperparameters near the MAP for the 3-point toy.
    inla.setTheta0(Eigen::Vector2d(0.0, -6.0));
    Eigen::Matrix2d H;
    H << 5.0, 0.0, 0.0, 5.0;
    inla.setHessian(H);
    inla.buildGrid();

    auto builder = makeBuilder();
    auto flat_prior = [](const Eigen::VectorXd&) { return 0.0; };
    inla.fit(y, builder, flat_prior);

    const Eigen::VectorXd& w = inla.finalWeights();
    EXPECT_NEAR(w.sum(), 1.0, 1e-10);
    // No weight should be negative (rho_k >= 0, w_k^grid has one possibly
    // negative center weight for some p/f0 combos, but the center weight
    // for p=2, f0=2 computed below comes out positive).
    for (Eigen::Index k = 0; k < w.size(); ++k) {
        EXPECT_GT(w(k), -1e-15);
    }
}

TEST_F(LaplaceINLATest, PredictionIsFiniteAndMatchesBMAOrder)
{
    // Sanity: INLA predictive mean + variance are finite and have the same
    // order of magnitude as BMA on a dense grid around the same MAP.
    gpr::LaplaceINLA inla;
    inla.setTheta0(Eigen::Vector2d(0.0, -6.0));
    Eigen::Matrix2d H;
    H << 5.0, 0.0, 0.0, 5.0;
    inla.setHessian(H);
    inla.buildGrid();
    auto builder = makeBuilder();
    auto flat_prior = [](const Eigen::VectorXd&) { return 0.0; };
    inla.fit(y, builder, flat_prior);
    auto inla_pred = inla.predict(y, builder);

    EXPECT_EQ(inla_pred.mean.size(), 3);
    EXPECT_EQ(inla_pred.variance.size(), 3);
    EXPECT_EQ(inla_pred.n_grid_points, 9);
    for (Eigen::Index i = 0; i < inla_pred.mean.size(); ++i) {
        EXPECT_TRUE(std::isfinite(inla_pred.mean(i)));
        EXPECT_GE(inla_pred.variance(i), 0.0);
    }

    // BMA uses its own (ls, noise) builder convention (log10 internally via
    // pow(10, .)). Set its grid so its MAP-ish centre lies near the Laplace
    // MAP (theta_star = (log_ls=0, log_noise=-6) in natural log).
    gpr::BayesianModelAveraging bma;
    bma.setGrid(-0.5, 0.5, 11, std::log10(std::exp(-7.0)),
                std::log10(std::exp(-5.0)), 11);
    auto bma_builder = makeBmaBuilder();
    bma.fit(y, bma_builder);
    auto bma_pred = bma.predict(y, bma_builder);

    // 5% tolerance on this 3-point synthetic toy. The real accuracy gate is
    // the CuH2 real-systems test (GPOptim-fgx).
    for (Eigen::Index i = 0; i < bma_pred.mean.size(); ++i) {
        const double scale = std::max(
            {1.0, std::fabs(bma_pred.mean(i)), std::fabs(inla_pred.mean(i))});
        EXPECT_NEAR(inla_pred.mean(i), bma_pred.mean(i), 0.05 * scale)
            << "INLA mean at point " << i
            << " deviates more than 5% from BMA reference";
    }
}

// phi = NLML - log p(theta). Two axial length scales sit at the same
// Gaussian penalty and the same prior value, so the lower NLML must take
// the larger posterior weight. The closed-form paths used to return the
// log likelihood, which inverted that comparison.
TEST_F(LaplaceINLATest, PosteriorWeightsFollowNlmlMinusLogPrior)
{
    const Eigen::Vector2d theta_star(0.0, -6.0);
    Eigen::Matrix2d H = Eigen::Matrix2d::Identity() * 5.0;
    auto log_prior = [](const Eigen::VectorXd& theta) {
        return -0.5 * theta(0) * theta(0);
    };
    auto builder = makeBuilder();

    const auto nlml_at = [&](gpr::LaplaceINLA::Likelihood likelihood,
                             const Eigen::VectorXd& theta) {
        auto [kernel, cross, diag] = builder(theta);
        (void)cross;
        (void)diag;
        const Eigen::SelfAdjointEigenSolver<gpr::EigenMatrix> solver(kernel);
        gpr::FactorizedLikelihood likelihood_factor;
        likelihood_factor.setEigendecomposition(solver.eigenvalues(),
                                                solver.eigenvectors(), y);
        const double noise = std::exp(theta(theta.size() - 1));
        if (likelihood == gpr::LaplaceINLA::Likelihood::T_CLOSED_FORM) {
            return likelihood_factor.evaluateTP(noise, 1.0, 1.0);
        }
        return likelihood_factor.evaluateGP(noise);
    };

    for (const auto likelihood:
         {gpr::LaplaceINLA::Likelihood::GAUSSIAN_CLOSED_FORM,
          gpr::LaplaceINLA::Likelihood::T_CLOSED_FORM}) {
        SCOPED_TRACE(likelihood == gpr::LaplaceINLA::Likelihood::T_CLOSED_FORM
                         ? "student-t"
                         : "gaussian");
        gpr::LaplaceINLA inla;
        inla.setLikelihood(likelihood);
        if (likelihood == gpr::LaplaceINLA::Likelihood::T_CLOSED_FORM)
            inla.setTPHyperprior(1.0, 1.0);
        inla.setTheta0(theta_star);
        inla.setHessian(H);
        inla.buildGrid();
        inla.fit(y, builder, log_prior);

        const auto& grid = inla.gridPoints();
        const Eigen::MatrixXd precision = inla.precisionMatrix();
        const Eigen::VectorXd& quadrature = inla.gridWeights();
        ASSERT_EQ(grid.size(), static_cast<std::size_t>(quadrature.size()));
        std::vector<double> phi(grid.size());
        std::vector<double> nlml(grid.size());
        for (std::size_t k = 0; k < grid.size(); ++k) {
            nlml[k] = nlml_at(likelihood, grid[k]);
            phi[k] = nlml[k] - log_prior(grid[k]);
        }
        const double phi_star =
            nlml_at(likelihood, inla.theta0()) - log_prior(inla.theta0());
        std::vector<double> delta(grid.size());
        double delta_min = std::numeric_limits<double>::infinity();
        for (std::size_t k = 0; k < grid.size(); ++k) {
            const Eigen::VectorXd step = grid[k] - inla.theta0();
            const double quad = 0.5 * step.dot(precision * step);
            delta[k] = phi[k] - phi_star - quad;
            delta_min = std::min(delta_min, delta[k]);
        }
        Eigen::VectorXd expected(static_cast<Eigen::Index>(grid.size()));
        double partition = 0.0;
        for (std::size_t k = 0; k < grid.size(); ++k) {
            expected(static_cast<Eigen::Index>(k)) =
                quadrature(static_cast<Eigen::Index>(k)) *
                std::exp(-(delta[k] - delta_min));
            partition += expected(static_cast<Eigen::Index>(k));
        }
        ASSERT_GT(partition, 0.0);
        expected /= partition;

        const Eigen::VectorXd& weights = inla.finalWeights();
        ASSERT_EQ(weights.size(), expected.size());
        for (Eigen::Index k = 0; k < weights.size(); ++k) {
            EXPECT_NEAR(weights(k), expected(k), 1e-8) << "grid point " << k;
        }

        int lower = -1;
        int higher = -1;
        for (std::size_t k = 0; k < grid.size(); ++k) {
            if (std::abs(grid[k](1) - theta_star(1)) > 1e-12) continue;
            if (std::abs(grid[k](0) - theta_star(0)) < 1e-12) continue;
            if (lower < 0 || nlml[k] < nlml[static_cast<std::size_t>(lower)])
                lower = static_cast<int>(k);
            if (higher < 0 || nlml[k] > nlml[static_cast<std::size_t>(higher)])
                higher = static_cast<int>(k);
        }
        ASSERT_GE(lower, 0);
        ASSERT_NE(lower, higher);
        EXPECT_LT(nlml[static_cast<std::size_t>(lower)],
                  nlml[static_cast<std::size_t>(higher)]);
        EXPECT_GT(weights(lower), weights(higher));
    }
}

TEST_F(LaplaceINLATest, ThrowsOnHessianWithoutPositiveCurvature)
{
    gpr::LaplaceINLA inla;
    inla.setTheta0(Eigen::Vector2d(0.0, -5.0));
    Eigen::Matrix2d H_bad;
    H_bad << -2.0, 0.0, 0.0, -1.0;
    EXPECT_THROW(inla.setHessian(H_bad), std::runtime_error);
}

TEST_F(LaplaceINLATest, MixedObservedInformationBuildsProperPrecision)
{
    gpr::LaplaceINLA inla;
    inla.setTheta0(Eigen::Vector2d(0.0, -5.0));
    Eigen::Matrix2d H_mixed;
    H_mixed << 1.0, 2.0, 2.0, 1.0;

    ASSERT_NO_THROW(inla.setHessian(H_mixed));
    ASSERT_NO_THROW(inla.buildGrid());

    const Eigen::MatrixXd precision = inla.precisionMatrix();
    ASSERT_EQ(precision.rows(), 2);
    ASSERT_EQ(precision.cols(), 2);
    ASSERT_TRUE(precision.allFinite());

    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(precision);
    ASSERT_EQ(solver.info(), Eigen::Success);
    EXPECT_GT(solver.eigenvalues().minCoeff(), 0.0);

    for (const auto& theta: inla.gridPoints()) {
        EXPECT_TRUE(theta.allFinite());
    }
}

}  // namespace tests
}  // namespace gpr
