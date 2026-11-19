// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>

#include "../../../backend/Macros.h"
#include "../../../gpr/ml/FactorizedLikelihood.h"
#include "../../../gpr/ml/NoiseGridSearch.h"

namespace gpr {
namespace tests {

class FactorizedLikelihoodTest : public ::testing::Test {
protected:
    gpr::FactorizedLikelihood likelihood;
    Eigen::Matrix3d K;
    Eigen::Vector3d y;

    void SetUp() override
    {
        // Symmetric positive definite matrix
        K << 4, 2, 1, 2, 5, 3, 1, 3, 6;

        y << 1.0, -0.5, 0.3;

        // Eigendecompose
        Eigen::SelfAdjointEigenSolver<Eigen::Matrix3d> solver(K);
        gpr::EigenMatrix eigvecs = solver.eigenvectors();
        Eigen::VectorXd eigvals = solver.eigenvalues();

        likelihood.setEigendecomposition(eigvals, eigvecs, y);
    }
};

TEST_F(FactorizedLikelihoodTest, GPLikelihoodFinite)
{
    double result = likelihood.evaluateGP(0.1);
    EXPECT_TRUE(std::isfinite(result))
        << "GP NLML at noise=0.1 should be finite, got " << result;
}

TEST_F(FactorizedLikelihoodTest, TPLikelihoodFinite)
{
    double result = likelihood.evaluateTP(0.1, 1e-20, 1e-20);
    EXPECT_TRUE(std::isfinite(result))
        << "TP NLML at noise=0.1 should be finite, got " << result;
}

TEST_F(FactorizedLikelihoodTest, AnalyticalPrefactorPositive)
{
    double pf = likelihood.analyticalPrefactor(0.1);
    EXPECT_GT(pf, 0.0) << "Analytical prefactor should be positive, got " << pf;
}

TEST_F(FactorizedLikelihoodTest, ProfiledScaleMatchesDirectMatrixFormula)
{
    // This is the implementation-level counterpart to the SymPy derivation:
    // sigma²* = yᵀ(K + noise I)⁻¹y / n and its substituted NLML.  Multiple
    // noise regimes catch accidental agreement at one conditioning scale.
    const std::array<double, 3> noises{1.0e-8, 0.1, 7.5};
    for (const double noise: noises) {
        const Eigen::Matrix3d C = K + noise * Eigen::Matrix3d::Identity();
        const double q = y.dot(C.ldlt().solve(y));
        const double expected_scale = q / static_cast<double>(y.size());
        const double expected_nlml =
            0.5 * static_cast<double>(y.size()) * (1.0 + std::log(2.0 * M_PI)) +
            0.5 * static_cast<double>(y.size()) * std::log(expected_scale) +
            0.5 * std::log(C.determinant());
        EXPECT_NEAR(likelihood.analyticalPrefactor(noise), expected_scale,
                    1.0e-12 * std::max(1.0, std::fabs(expected_scale)));
        EXPECT_NEAR(likelihood.evaluateGP(noise), expected_nlml,
                    1.0e-12 * std::max(1.0, std::fabs(expected_nlml)));
    }
}

TEST_F(FactorizedLikelihoodTest, TPPrefactorPositive)
{
    double pf = likelihood.tpPrefactor(0.1, 1e-20, 1e-20);
    EXPECT_GT(pf, 0.0) << "TP prefactor should be positive, got " << pf;
}

TEST_F(FactorizedLikelihoodTest, GPLikelihoodVariesWithNoise)
{
    double nlml_a = likelihood.evaluateGP(0.1);
    double nlml_b = likelihood.evaluateGP(10.0);

    // The NLML should differ at different noise levels (not exactly the same)
    EXPECT_NE(nlml_a, nlml_b)
        << "NLML should differ at noise=0.1 vs noise=10.0.";

    // Both should be finite
    EXPECT_TRUE(std::isfinite(nlml_a));
    EXPECT_TRUE(std::isfinite(nlml_b));

    // The grid search optimum should be better (lower) than both extremes
    gpr::NoiseGridSearch searcher(40, 2);
    gpr::NoiseSearchResult result = searcher.searchGP(likelihood);
    EXPECT_LE(result.best_likelihood, nlml_a)
        << "Grid search optimum should be <= NLML at noise=0.1.";
    EXPECT_LE(result.best_likelihood, nlml_b)
        << "Grid search optimum should be <= NLML at noise=10.0.";
}

TEST_F(FactorizedLikelihoodTest, NoiseGridSearchGPConverges)
{
    gpr::NoiseGridSearch searcher(40, 2);
    gpr::NoiseSearchResult result = searcher.searchGP(likelihood);

    EXPECT_GT(result.best_noise, 0.0) << "Best noise should be positive.";
    EXPECT_TRUE(std::isfinite(result.best_likelihood))
        << "Best likelihood should be finite.";
    EXPECT_GT(result.total_evaluations, 0)
        << "Should have performed at least one evaluation.";
}

TEST_F(FactorizedLikelihoodTest, NoiseGridSearchTPConverges)
{
    gpr::NoiseGridSearch searcher(40, 2);
    gpr::NoiseSearchResult result = searcher.searchTP(likelihood, 1e-20, 1e-20);

    EXPECT_GT(result.best_noise, 0.0) << "Best noise should be positive.";
    EXPECT_TRUE(std::isfinite(result.best_likelihood))
        << "Best likelihood should be finite.";
    EXPECT_GT(result.total_evaluations, 0)
        << "Should have performed at least one evaluation.";
}

TEST_F(FactorizedLikelihoodTest, SelfDistanceZeroNoise)
{
    double result = likelihood.evaluateGP(1e-15);
    EXPECT_TRUE(std::isfinite(result))
        << "GP NLML at near-zero noise should be finite for SPD K, got "
        << result;
}

}  // namespace tests
}  // namespace gpr
