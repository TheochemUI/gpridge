// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>

#include "../../../backend/Macros.h"
#include "../../../gpr/ml/RandomFourierFeatures.h"

namespace gpr {
namespace tests {

class RandomFourierFeaturesTest : public ::testing::Test {
protected:
    static constexpr int kInputDim = 3;
    static constexpr int kNFeatures = 100;
    static constexpr double kLengthscale = 1.0;
    static constexpr int kSeed = 42;
};

TEST_F(RandomFourierFeaturesTest, TransformDimension)
{
    RandomFourierFeatures rff(kNFeatures, kLengthscale, kInputDim, kSeed);
    Eigen::VectorXd x = Eigen::VectorXd::Random(kInputDim);
    Eigen::VectorXd phi = rff.transform(x);
    EXPECT_EQ(phi.size(), kNFeatures);
}

TEST_F(RandomFourierFeaturesTest, ApproximateKernelSymmetric)
{
    RandomFourierFeatures rff(kNFeatures, kLengthscale, kInputDim, kSeed);

    const int n = 5;
    EigenMatrix X = EigenMatrix::Random(n, kInputDim);
    EigenMatrix K_approx = rff.approximateKernel(X);

    EXPECT_EQ(K_approx.rows(), n);
    EXPECT_EQ(K_approx.cols(), n);

    // Check symmetry
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            EXPECT_NEAR(K_approx(i, j), K_approx(j, i), 1e-12)
                << "Approximate kernel should be symmetric at (" << i << ","
                << j << ")";
        }
    }
}

TEST_F(RandomFourierFeaturesTest, ApproximateKernelConverges)
{
    // With many features, RFF should approximate the true SE kernel.
    const int n_features_large = 10000;
    RandomFourierFeatures rff(n_features_large, kLengthscale, kInputDim, kSeed);

    const int n = 4;
    EigenMatrix X = EigenMatrix::Random(n, kInputDim);
    EigenMatrix K_approx = rff.approximateKernel(X);

    // Compute true SE kernel: K(x,y) = exp(-||x-y||^2 / (2*l^2))
    EigenMatrix K_true(n, n);
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            double sqdist = (X.row(i) - X.row(j)).squaredNorm();
            K_true(i, j) =
                std::exp(-sqdist / (2.0 * kLengthscale * kLengthscale));
        }
    }

    // With 10k features the approximation should be within ~0.1 of true kernel
    for (int i = 0; i < n; ++i) {
        for (int j = 0; j < n; ++j) {
            EXPECT_NEAR(K_approx(i, j), K_true(i, j), 0.1)
                << "RFF kernel should converge to SE kernel at (" << i << ","
                << j << ")";
        }
    }
}

TEST_F(RandomFourierFeaturesTest, ReproducibleWithSeed)
{
    RandomFourierFeatures rff1(kNFeatures, kLengthscale, kInputDim, kSeed);
    RandomFourierFeatures rff2(kNFeatures, kLengthscale, kInputDim, kSeed);

    Eigen::VectorXd x = Eigen::VectorXd::Ones(kInputDim) * 0.5;
    Eigen::VectorXd phi1 = rff1.transform(x);
    Eigen::VectorXd phi2 = rff2.transform(x);

    EXPECT_EQ(phi1.size(), phi2.size());
    for (int i = 0; i < phi1.size(); ++i) {
        EXPECT_DOUBLE_EQ(phi1(i), phi2(i))
            << "Same seed should produce identical features at index " << i;
    }
}

TEST_F(RandomFourierFeaturesTest, BatchMatchesSingle)
{
    RandomFourierFeatures rff(kNFeatures, kLengthscale, kInputDim, kSeed);

    const int n = 3;
    EigenMatrix X = EigenMatrix::Random(n, kInputDim);
    EigenMatrix Phi = rff.transformBatch(X);

    EXPECT_EQ(Phi.rows(), n);
    EXPECT_EQ(Phi.cols(), kNFeatures);

    for (int i = 0; i < n; ++i) {
        Eigen::VectorXd phi_i = rff.transform(X.row(i).transpose());
        for (int j = 0; j < kNFeatures; ++j) {
            EXPECT_NEAR(Phi(i, j), phi_i(j), 1e-12)
                << "Batch and single transform should agree at (" << i << ","
                << j << ")";
        }
    }
}

TEST_F(RandomFourierFeaturesTest, RFFPredictionQuality)
{
    // Train a simple GP via RFF features and verify predictions match exact GP.
    // This tests that RFF doesn't degrade prediction quality significantly.
    const int n_train = 10;
    const int n_test = 3;
    const int dim = 2;
    const double noise = 1e-4;

    Eigen::MatrixXd X_train(n_train, dim);
    Eigen::VectorXd y_train(n_train);
    for (int i = 0; i < n_train; ++i) {
        X_train(i, 0) = -1.0 + 2.0 * i / (n_train - 1);
        X_train(i, 1) = 0.0;
        y_train(i) = std::sin(X_train(i, 0));  // simple function
    }

    Eigen::MatrixXd X_test(n_test, dim);
    X_test << -0.5, 0.0, 0.0, 0.0, 0.5, 0.0;

    // Exact GP prediction
    double ls = 1.0;
    Eigen::MatrixXd K_exact(n_train, n_train);
    for (int i = 0; i < n_train; ++i)
        for (int j = 0; j < n_train; ++j)
            K_exact(i, j) =
                std::exp(-(X_train.row(i) - X_train.row(j)).squaredNorm() /
                         (2 * ls * ls));
    K_exact.diagonal().array() += noise;
    Eigen::VectorXd alpha_exact = K_exact.llt().solve(y_train);

    Eigen::VectorXd pred_exact(n_test);
    for (int t = 0; t < n_test; ++t) {
        double pred = 0;
        for (int i = 0; i < n_train; ++i) {
            pred += alpha_exact(i) *
                    std::exp(-(X_test.row(t) - X_train.row(i)).squaredNorm() /
                             (2 * ls * ls));
        }
        pred_exact(t) = pred;
    }

    // RFF GP prediction
    const int n_features = 5000;
    RandomFourierFeatures rff(n_features, ls, dim, 42);
    Eigen::MatrixXd Phi_train = rff.transformBatch(X_train);
    Eigen::MatrixXd K_rff = Phi_train * Phi_train.transpose();
    K_rff.diagonal().array() += noise;
    Eigen::VectorXd alpha_rff = K_rff.llt().solve(y_train);

    Eigen::MatrixXd Phi_test = rff.transformBatch(X_test);
    Eigen::VectorXd pred_rff = Phi_test * Phi_train.transpose() * alpha_rff;

    // RFF predictions should be close to exact GP
    for (int t = 0; t < n_test; ++t) {
        EXPECT_NEAR(pred_rff(t), pred_exact(t), 0.1)
            << "RFF prediction at test point " << t
            << " deviates from exact GP";
    }
}

}  // namespace tests
}  // namespace gpr
