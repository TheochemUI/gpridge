// SPDX-License-Identifier: MIT
// Copyright (c) 2022 Theochem @ Haskoli Islands
// See LICENSE for details.

/**
 * Unit tests for OpenMP parallel correctness.
 *
 * Verifies that parallelized code paths produce deterministic, identical
 * results regardless of thread count. Catches race conditions and
 * non-determinism in parallel reductions.
 *
 * These are pure UNIT tests with synthetic data - no CuH2, PET-MAD, or
 * other integration-level dependencies.
 */

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>

#include "../../../gpr/ml/ARDGridSearch.h"
#include "../../../gpr/ml/BayesianModelAveraging.h"

#ifdef USE_OPENMP
#include <omp.h>
#endif

namespace gpr {
namespace tests {

class ParallelCorrectnessTest : public ::testing::Test {
protected:
    // Small synthetic dataset for fast unit testing
    Eigen::VectorXd y;
    Eigen::VectorXd x;

    void SetUp() override
    {
        // 10-point synthetic GP regression problem
        const int n = 10;
        x.resize(n);
        y.resize(n);

        // Simple 1D data: y = sin(x) + noise
        for (int i = 0; i < n; ++i) {
            x(i) = static_cast<double>(i) / (n - 1) * 4.0;  // [0, 4]
            y(i) = std::sin(x(i)) + 0.01 * (i % 3 - 1);     // small noise
        }
    }

    void setThreads(int n)
    {
#ifdef USE_OPENMP
        omp_set_num_threads(n);
#else
        (void)n;  // suppress unused warning
#endif
    }

    // RBF kernel builder for ARDGridSearch
    gpr::KernelMatrixBuilder makeARDKernelBuilder()
    {
        return [this](const std::vector<double>& ls,
                      double noise) -> gpr::EigenMatrix {
            const int n = static_cast<int>(y.size());
            gpr::EigenMatrix K(n, n);
            double ls_val = ls.empty() ? 1.0 : ls[0];
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    double d = x(i) - x(j);
                    K(i, j) = std::exp(-0.5 * d * d / (ls_val * ls_val));
                }
            }
            K.diagonal().array() += noise;
            return K;
        };
    }

    // Kernel builder for BMA (returns tuple)
    gpr::BayesianModelAveraging::KernelBuilder makeBMAKernelBuilder()
    {
        return [this](double ls, double /*noise*/)
                   -> std::tuple<gpr::EigenMatrix, gpr::EigenMatrix,
                                 Eigen::VectorXd> {
            const int n = static_cast<int>(y.size());
            gpr::EigenMatrix K(n, n);
            for (int i = 0; i < n; ++i) {
                for (int j = 0; j < n; ++j) {
                    double d = x(i) - x(j);
                    K(i, j) = std::exp(-0.5 * d * d / (ls * ls));
                }
            }
            return {K, K, Eigen::VectorXd::Ones(n)};
        };
    }
};

// -----------------------------------------------------------------------------
// ARDGridSearch parallel correctness
// -----------------------------------------------------------------------------

TEST_F(ParallelCorrectnessTest, ARDGridSearchDeterministicAcrossThreads)
{
    gpr::ARDGridSearch searcher(5,     // n_ls_per_dim
                                5,     // n_noise
                                0,     // n_refine
                                -1.0,  // log_ls_min
                                1.0,   // log_ls_max
                                -6.0,  // log_noise_min
                                -2.0   // log_noise_max
    );

    auto kernel_builder = makeARDKernelBuilder();

    // Run with 1 thread (baseline)
    setThreads(1);
    gpr::ARDSearchResult result_1t = searcher.searchGP(y, kernel_builder, 1);

    // Run with 4 threads
    setThreads(4);
    gpr::ARDSearchResult result_4t = searcher.searchGP(y, kernel_builder, 1);

    // Run with 8 threads
    setThreads(8);
    gpr::ARDSearchResult result_8t = searcher.searchGP(y, kernel_builder, 1);

    // All results must match exactly (same best configuration)
    EXPECT_DOUBLE_EQ(result_1t.best_likelihood, result_4t.best_likelihood)
        << "ARDGridSearch: 1-thread vs 4-thread likelihood mismatch";
    EXPECT_DOUBLE_EQ(result_1t.best_likelihood, result_8t.best_likelihood)
        << "ARDGridSearch: 1-thread vs 8-thread likelihood mismatch";

    EXPECT_DOUBLE_EQ(result_1t.best_noise, result_4t.best_noise)
        << "ARDGridSearch: 1-thread vs 4-thread noise mismatch";
    EXPECT_DOUBLE_EQ(result_1t.best_noise, result_8t.best_noise)
        << "ARDGridSearch: 1-thread vs 8-thread noise mismatch";

    ASSERT_EQ(result_1t.best_lengthscales.size(),
              result_4t.best_lengthscales.size());
    ASSERT_EQ(result_1t.best_lengthscales.size(),
              result_8t.best_lengthscales.size());

    for (size_t i = 0; i < result_1t.best_lengthscales.size(); ++i) {
        EXPECT_DOUBLE_EQ(result_1t.best_lengthscales[i],
                         result_4t.best_lengthscales[i])
            << "ARDGridSearch: lengthscale[" << i << "] mismatch (1t vs 4t)";
        EXPECT_DOUBLE_EQ(result_1t.best_lengthscales[i],
                         result_8t.best_lengthscales[i])
            << "ARDGridSearch: lengthscale[" << i << "] mismatch (1t vs 8t)";
    }

    // Total evaluations must be consistent
    EXPECT_EQ(result_1t.total_evaluations, result_4t.total_evaluations);
    EXPECT_EQ(result_1t.total_evaluations, result_8t.total_evaluations);
}

TEST_F(ParallelCorrectnessTest, ARDGridSearch2DDeterministic)
{
    // Test with n_pairtypes=2 (different code path)
    gpr::ARDGridSearch searcher(3,     // n_ls_per_dim (smaller for speed)
                                3,     // n_noise
                                0,     // n_refine
                                -0.5,  // log_ls_min
                                0.5,   // log_ls_max
                                -5.0,  // log_noise_min
                                -3.0   // log_noise_max
    );

    // 2D ARD kernel builder
    gpr::KernelMatrixBuilder kernel_builder =
        [this](const std::vector<double>& ls,
               double noise) -> gpr::EigenMatrix {
        const int n = static_cast<int>(y.size());
        gpr::EigenMatrix K(n, n);
        // Use first lengthscale for simplicity
        double ls_val = ls.empty() ? 1.0 : ls[0];
        for (int i = 0; i < n; ++i) {
            for (int j = 0; j < n; ++j) {
                double d = x(i) - x(j);
                K(i, j) = std::exp(-0.5 * d * d / (ls_val * ls_val));
            }
        }
        K.diagonal().array() += noise;
        return K;
    };

    setThreads(1);
    gpr::ARDSearchResult result_1t = searcher.searchGP(y, kernel_builder, 2);

    setThreads(4);
    gpr::ARDSearchResult result_4t = searcher.searchGP(y, kernel_builder, 2);

    EXPECT_DOUBLE_EQ(result_1t.best_likelihood, result_4t.best_likelihood)
        << "ARDGridSearch 2D: likelihood differs across thread counts";
    EXPECT_DOUBLE_EQ(result_1t.best_noise, result_4t.best_noise)
        << "ARDGridSearch 2D: noise differs across thread counts";
}

// -----------------------------------------------------------------------------
// BayesianModelAveraging parallel correctness
// -----------------------------------------------------------------------------

TEST_F(ParallelCorrectnessTest, BMAFitDeterministicAcrossThreads)
{
    gpr::BayesianModelAveraging bma;
    bma.setGrid(-0.5, 0.5, 4, -5.0, -2.0, 4);  // 16 models

    auto kernel_builder = makeBMAKernelBuilder();

    // Fit with 1 thread
    setThreads(1);
    bma.fit(y, kernel_builder);
    std::vector<double> weights_1t = bma.getWeights();

    // Fit with 4 threads
    setThreads(4);
    bma.fit(y, kernel_builder);
    std::vector<double> weights_4t = bma.getWeights();

    // Fit with 8 threads
    setThreads(8);
    bma.fit(y, kernel_builder);
    std::vector<double> weights_8t = bma.getWeights();

    ASSERT_EQ(weights_1t.size(), weights_4t.size());
    ASSERT_EQ(weights_1t.size(), weights_8t.size());

    // Weights must match within floating-point tolerance
    // (log-sum-exp is numerically sensitive but deterministic)
    const double tol = 1e-12;
    for (size_t i = 0; i < weights_1t.size(); ++i) {
        EXPECT_NEAR(weights_1t[i], weights_4t[i], tol)
            << "BMA weight[" << i << "] differs (1t vs 4t)";
        EXPECT_NEAR(weights_1t[i], weights_8t[i], tol)
            << "BMA weight[" << i << "] differs (1t vs 8t)";
    }

    // Sum of weights must be 1.0
    double sum_1t = 0.0, sum_4t = 0.0, sum_8t = 0.0;
    for (size_t i = 0; i < weights_1t.size(); ++i) {
        sum_1t += weights_1t[i];
        sum_4t += weights_4t[i];
        sum_8t += weights_8t[i];
    }
    EXPECT_NEAR(sum_1t, 1.0, 1e-10);
    EXPECT_NEAR(sum_4t, 1.0, 1e-10);
    EXPECT_NEAR(sum_8t, 1.0, 1e-10);
}

TEST_F(ParallelCorrectnessTest, BMAPredictDeterministicAcrossThreads)
{
    gpr::BayesianModelAveraging bma;
    bma.setGrid(-0.5, 0.5, 4, -5.0, -2.0, 4);

    auto kernel_builder = makeBMAKernelBuilder();

    // Fit once (deterministic setup)
    setThreads(1);
    bma.fit(y, kernel_builder);

    // Predict with 1 thread
    setThreads(1);
    gpr::BMAPrediction pred_1t = bma.predict(y, kernel_builder);

    // Predict with 4 threads
    setThreads(4);
    gpr::BMAPrediction pred_4t = bma.predict(y, kernel_builder);

    const double tol = 1e-12;
    ASSERT_EQ(pred_1t.mean.size(), pred_4t.mean.size());

    for (int i = 0; i < pred_1t.mean.size(); ++i) {
        EXPECT_NEAR(pred_1t.mean(i), pred_4t.mean(i), tol)
            << "BMA mean[" << i << "] differs across thread counts";
        EXPECT_NEAR(pred_1t.variance(i), pred_4t.variance(i), tol)
            << "BMA variance[" << i << "] differs across thread counts";
    }
}

// -----------------------------------------------------------------------------
// Stress tests for race condition detection
// -----------------------------------------------------------------------------

TEST_F(ParallelCorrectnessTest, ARDGridSearchRepeatedRunsConsistent)
{
    // Run the same search 5 times with high thread count
    // All runs must produce identical results (no race conditions)
    gpr::ARDGridSearch searcher(5, 5, 0, -1.0, 1.0, -6.0, -2.0);
    auto kernel_builder = makeARDKernelBuilder();

    setThreads(8);

    gpr::ARDSearchResult baseline = searcher.searchGP(y, kernel_builder, 1);

    for (int run = 0; run < 5; ++run) {
        gpr::ARDSearchResult result = searcher.searchGP(y, kernel_builder, 1);

        EXPECT_DOUBLE_EQ(baseline.best_likelihood, result.best_likelihood)
            << "ARDGridSearch: run " << run << " differs from baseline";
        EXPECT_DOUBLE_EQ(baseline.best_noise, result.best_noise)
            << "ARDGridSearch: run " << run << " noise differs";

        for (size_t i = 0; i < baseline.best_lengthscales.size(); ++i) {
            EXPECT_DOUBLE_EQ(baseline.best_lengthscales[i],
                             result.best_lengthscales[i])
                << "ARDGridSearch: run " << run << " lengthscale[" << i
                << "] differs";
        }
    }
}

TEST_F(ParallelCorrectnessTest, BMAFitRepeatedRunsConsistent)
{
    // Run BMA fit 5 times with high thread count
    gpr::BayesianModelAveraging bma;
    bma.setGrid(-0.5, 0.5, 4, -5.0, -2.0, 4);
    auto kernel_builder = makeBMAKernelBuilder();

    setThreads(8);

    bma.fit(y, kernel_builder);
    std::vector<double> baseline = bma.getWeights();

    for (int run = 0; run < 5; ++run) {
        bma.fit(y, kernel_builder);
        std::vector<double> weights = bma.getWeights();

        ASSERT_EQ(baseline.size(), weights.size());
        for (size_t i = 0; i < baseline.size(); ++i) {
            EXPECT_DOUBLE_EQ(baseline[i], weights[i])
                << "BMA: run " << run << " weight[" << i << "] differs";
        }
    }
}

}  // namespace tests
}  // namespace gpr
