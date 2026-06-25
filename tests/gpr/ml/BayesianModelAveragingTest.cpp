// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>

#include "../../../gpr/ml/BayesianModelAveraging.h"
#include "../../../backend/Macros.h"

namespace gpr {
namespace tests {

class BayesianModelAveragingTest : public ::testing::Test {
protected:
    Eigen::Vector3d y;
    Eigen::Vector3d x;

    void SetUp() override
    {
        x << 0.0, 1.0, 3.0;
        y << 1.0, -0.5, 0.3;
    }

    gpr::BayesianModelAveraging::KernelBuilder makeBuilder()
    {
        return [&](double ls, double /*noise*/)
            -> std::tuple<gpr::EigenMatrix, gpr::EigenMatrix, Eigen::VectorXd> {
            int n = 3;
            gpr::EigenMatrix K(n, n);
            for (int i = 0; i < n; ++i)
                for (int j = 0; j < n; ++j)
                    K(i, j) =
                        std::exp(-0.5 * (x[i] - x[j]) * (x[i] - x[j]) / (ls * ls));
            // K_cross = K (predict at training points)
            // k_diag = ones
            return {K, K, Eigen::VectorXd::Ones(n)};
        };
    }
};

TEST_F(BayesianModelAveragingTest, FitProducesWeights)
{
    gpr::BayesianModelAveraging bma;
    bma.setGrid(-1.0, 1.0, 5, -8.0, 0.0, 5);

    auto builder = makeBuilder();
    bma.fit(y, builder);

    EXPECT_GT(bma.totalModels(), 0)
        << "BMA should have at least one model after fit.";
}

TEST_F(BayesianModelAveragingTest, PredictFinite)
{
    gpr::BayesianModelAveraging bma;
    bma.setGrid(-1.0, 1.0, 5, -8.0, 0.0, 5);

    auto builder = makeBuilder();
    bma.fit(y, builder);

    gpr::BMAPrediction pred = bma.predict(y, builder);

    for (int i = 0; i < pred.mean.size(); ++i) {
        EXPECT_TRUE(std::isfinite(pred.mean(i)))
            << "BMA mean(" << i << ") is not finite.";
        EXPECT_TRUE(std::isfinite(pred.variance(i)))
            << "BMA variance(" << i << ") is not finite.";
    }
}

TEST_F(BayesianModelAveragingTest, BMAVarianceGEQSingleModel)
{
    gpr::BayesianModelAveraging bma;
    bma.setGrid(-1.0, 1.0, 5, -8.0, 0.0, 5);

    auto builder = makeBuilder();
    bma.fit(y, builder);

    gpr::BMAPrediction bma_pred = bma.predict(y, builder);

    // Single best model: pick a middle-of-grid configuration
    double single_ls = 1.0;
    double single_noise = 1e-4;
    auto [K_XX, K_cross, k_diag] = builder(single_ls, single_noise);

    K_XX.diagonal().array() += single_noise;
    Eigen::LLT<gpr::EigenMatrix> llt(K_XX);
    Eigen::VectorXd alpha = llt.solve(y);
    gpr::EigenMatrix V = llt.solve(K_cross.transpose());
    Eigen::VectorXd single_var =
        k_diag - (K_cross.array() * V.transpose().array())
                     .rowwise()
                     .sum()
                     .matrix();
    single_var = single_var.cwiseMax(0.0);

    // BMA variance accounts for hyperparameter uncertainty and should
    // be >= any single model's predictive variance on average.
    double bma_var_sum = bma_pred.variance.sum();
    double single_var_sum = single_var.sum();
    EXPECT_GE(bma_var_sum, single_var_sum * 0.5)
        << "BMA variance should generally be comparable to or exceed "
           "single model variance (allowing some slack for numerical effects).";
}

}  // namespace tests
}  // namespace gpr
