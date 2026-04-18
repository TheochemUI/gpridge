// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>

#include "../../../backend/Macros.h"
#include "../../../gpr/ml/LaplaceINLA.h"
#include "../../../gpr/ml/ObservationLikelihood.h"

namespace gpr {
namespace tests {

// Bernoulli-probit likelihood: y in {-1, +1}, p(y|f) = Phi(y * f).
// Log-concave; closed-form grad and Hessian from R&W eq 3.9, 3.15 (probit).
class BernoulliProbit : public gpr::ObservationLikelihood {
public:
    double logProb(const Eigen::VectorXd& y,
                   const Eigen::VectorXd& f) const override
    {
        double s = 0.0;
        for (Eigen::Index i = 0; i < f.size(); ++i) {
            const double z = y(i) * f(i);
            const double Phi = 0.5 * (1.0 + std::erf(z / std::sqrt(2.0)));
            s += std::log(std::max(Phi, 1e-300));
        }
        return s;
    }
    Eigen::VectorXd gradLogProb(const Eigen::VectorXd& y,
                                const Eigen::VectorXd& f) const override
    {
        Eigen::VectorXd g(f.size());
        for (Eigen::Index i = 0; i < f.size(); ++i) {
            const double z = y(i) * f(i);
            const double phi =
                std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI);
            const double Phi =
                0.5 * (1.0 + std::erf(z / std::sqrt(2.0)));
            g(i) = y(i) * phi / std::max(Phi, 1e-300);
        }
        return g;
    }
    Eigen::VectorXd negHessDiag(const Eigen::VectorXd& y,
                                const Eigen::VectorXd& f) const override
    {
        Eigen::VectorXd W(f.size());
        for (Eigen::Index i = 0; i < f.size(); ++i) {
            const double z = y(i) * f(i);
            const double phi =
                std::exp(-0.5 * z * z) / std::sqrt(2.0 * M_PI);
            const double Phi =
                0.5 * (1.0 + std::erf(z / std::sqrt(2.0)));
            const double r = phi / std::max(Phi, 1e-300);
            W(i) = r * (r + z);  // >= 0 for probit (log-concave)
        }
        return W;
    }
};

TEST(ObservationLikelihoodTest, BernoulliProbitNewtonConverges)
{
    Eigen::Vector2d y; y << 1.0, -1.0;
    gpr::EigenMatrix K(2, 2);
    K << 1.0, 0.3,
         0.3, 1.0;
    BernoulliProbit lik;

    Eigen::VectorXd f_mode = gpr::findFMode(K, y, lik);
    ASSERT_EQ(f_mode.size(), 2);
    // With y = (+1, -1) and symmetric K, the mode must be antisymmetric
    // f = (a, -a). Verify to 1e-6.
    EXPECT_NEAR(f_mode(0) + f_mode(1), 0.0, 1e-6);
    EXPECT_GT(f_mode(0), 0.0);
    EXPECT_LT(f_mode(1), 0.0);

    // Gradient at the mode must be (approximately) parallel to K^-1 f_mode
    // (the R&W stationarity condition f = K * grad log p(y|f)).
    Eigen::LLT<gpr::EigenMatrix> llt(K);
    Eigen::VectorXd grad_at_mode = lik.gradLogProb(y, f_mode);
    Eigen::VectorXd K_grad = K * grad_at_mode;
    EXPECT_NEAR((f_mode - K_grad).norm(), 0.0, 1e-6)
        << "Stationarity f = K * grad violated at reported mode";
}

TEST(ObservationLikelihoodTest, LaplaceMarginalFiniteAndNegative)
{
    Eigen::Vector2d y; y << 1.0, -1.0;
    gpr::EigenMatrix K(2, 2);
    K << 1.0, 0.3,
         0.3, 1.0;
    BernoulliProbit lik;

    Eigen::VectorXd f_mode = gpr::findFMode(K, y, lik);
    const double L = gpr::laplaceMarginalLogLik(K, y, f_mode, lik);

    EXPECT_TRUE(std::isfinite(L));
    // Categorical y: log p(y|theta) <= 0 (probabilities bounded by 1).
    EXPECT_LE(L, 0.0);
}

TEST(ObservationLikelihoodTest, LaplaceINLAThrowsIfNonGaussianWithoutOL)
{
    gpr::LaplaceINLA inla;
    inla.setTheta0(Eigen::Vector2d(0.0, -5.0));
    Eigen::Matrix2d H = 2.0 * Eigen::Matrix2d::Identity();
    inla.setHessian(H);
    inla.buildGrid();
    inla.setLikelihood(gpr::LaplaceINLA::Likelihood::NON_GAUSSIAN);

    auto kb = [](const Eigen::VectorXd& /*theta*/)
        -> std::tuple<gpr::EigenMatrix, gpr::EigenMatrix, Eigen::VectorXd> {
        gpr::EigenMatrix K = gpr::EigenMatrix::Identity(2, 2);
        return {K, K, Eigen::VectorXd::Ones(2)};
    };
    Eigen::Vector2d y(1.0, -1.0);
    auto flat_prior = [](const Eigen::VectorXd&) { return 0.0; };

    EXPECT_THROW(inla.fit(y, kb, flat_prior), std::runtime_error);
}

}  // namespace tests
}  // namespace gpr
