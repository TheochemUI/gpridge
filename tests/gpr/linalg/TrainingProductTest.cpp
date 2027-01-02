// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <limits>

#include "../../../gpr/linalg/CompensatedSum.h"
#include "../../../gpr/linalg/ExactSum.h"
#include "../../../gpr/linalg/LinalgThreads.h"
#include "../../../gpr/linalg/TileParallel.h"
#include "../../../gpr/linalg/TrainingCholesky.h"
#include "../../../gpr/linalg/TrainingProduct.h"
#include "../../../gpr/ml/gp/StableBasis.h"

namespace {
class TrainingProductTest : public ::testing::Test {
protected:
    void SetUp() override
    {
        const char* path = std::getenv("GPR_TRAINING_PRODUCT_LIB");
        device = path && *path;
        gpr::linalg::configureTrainingProductLibrary(device ? path : "");
    }
    void TearDown() override
    {
        gpr::linalg::configureTrainingProductLibrary("");
    }
    bool device = false;
};

Eigen::MatrixXd fixture(int rows, int columns, double phase)
{
    return Eigen::MatrixXd::NullaryExpr(rows, columns, [=](int i, int j) {
        return std::sin((i + 1) * 0.17 + (j + 1) * 0.31 + phase);
    });
}

TEST_F(TrainingProductTest, RectangularTransposesAndStridedOutputs)
{
    constexpr int m = 131, n = 129, k = 137;
    for (bool ta: {false, true}) {
        for (bool tb: {false, true}) {
            SCOPED_TRACE(::testing::Message() << "transpose " << ta << tb);
            const int ar = ta ? k : m, ac = ta ? m : k;
            const int br = tb ? n : k, bc = tb ? k : n;
            const Eigen::MatrixXd a_store = fixture(ar + 3, ac, 0.2);
            const Eigen::MatrixXd b_store = fixture(br + 7, bc, 0.7);
            const auto a = a_store.topRows(ar);
            const auto b = b_store.topRows(br);
            Eigen::MatrixXd output = Eigen::MatrixXd::Constant(m + 5, n, 19.0);
            auto c = output.topRows(m);
            if (device) {
                ASSERT_TRUE(gpr::linalg::tryTrainingProduct(a, b, c, ta, tb));
            } else {
                EXPECT_FALSE(gpr::linalg::tryTrainingProduct(a, b, c, ta, tb));
                c = gpr::linalg::trainingProduct(a, b, ta, tb);
            }
            EXPECT_EQ(output.bottomRows(5).minCoeff(), 19.0);
            EXPECT_EQ(output.bottomRows(5).maxCoeff(), 19.0);
            for (int j = 0; j < n; ++j) {
                for (int i = 0; i < m; ++i) {
                    gpr::linalg::CompensatedSum reference, magnitude;
                    for (int p = 0; p < k; ++p) {
                        const double left = ta ? a(p, i) : a(i, p);
                        const double right = tb ? b(j, p) : b(p, j);
                        reference.addProduct(left, right);
                        magnitude.addProduct(std::fabs(left), std::fabs(right));
                    }
                    EXPECT_NEAR(c(i, j), reference.value(),
                                16 * std::numeric_limits<double>::epsilon() *
                                    magnitude.value());
                }
            }
        }
    }
}

TEST_F(TrainingProductTest, GramPreservesFactorAndSolveResiduals)
{
    const Eigen::MatrixXd a = fixture(151, 129, 0.1);
    Eigen::MatrixXd gram = gpr::linalg::trainingProduct(a, a, true);
    gram.diagonal().array() += 1e-5;
    Eigen::LLT<Eigen::MatrixXd> factor(gram);
    ASSERT_EQ(factor.info(), Eigen::Success);
    const Eigen::MatrixXd lower = factor.matrixL();
    const Eigen::VectorXd rhs = Eigen::VectorXd::LinSpaced(129, -1.0, 1.0);
    const Eigen::VectorXd solution = factor.solve(rhs);
    EXPECT_LT((lower * lower.transpose() - gram).norm() / gram.norm(), 1e-14);
    EXPECT_LT((gram * solution - rhs).norm() /
                  (gram.norm() * solution.norm() + rhs.norm()),
              1e-14);
    const Eigen::MatrixXd reference = a.transpose() * a;
    EXPECT_LT(
        (gram - 1e-5 * Eigen::MatrixXd::Identity(129, 129) - reference).norm() /
            reference.norm(),
        1e-14);
}

TEST_F(TrainingProductTest, EmptyInnerDimensionAndShapeErrors)
{
    const Eigen::MatrixXd a(7, 0), b(0, 5);
    const auto c = gpr::linalg::trainingProduct(a, b);
    EXPECT_EQ(c.rows(), 7);
    EXPECT_EQ(c.cols(), 5);
    EXPECT_EQ(c.norm(), 0.0);
    EXPECT_THROW(gpr::linalg::trainingProduct(Eigen::MatrixXd(2, 3),
                                              Eigen::MatrixXd(4, 2)),
                 std::invalid_argument);
}

TEST_F(TrainingProductTest, BlockedCholeskyUsesLowerTriangleAndPreservesSolve)
{
    constexpr int n = 641;
    const Eigen::MatrixXd a = fixture(n, 173, 0.4);
    Eigen::MatrixXd covariance = a * a.transpose();
    covariance.diagonal().array() += 0.25;
    Eigen::MatrixXd lower = covariance;
    lower.triangularView<Eigen::StrictlyUpper>().setConstant(
        std::numeric_limits<double>::quiet_NaN());
    ASSERT_TRUE(gpr::linalg::trainingCholeskyLower(lower));
    EXPECT_LT(
        (lower * lower.transpose() - covariance).norm() / covariance.norm(),
        1e-14);
    const Eigen::VectorXd rhs = Eigen::VectorXd::LinSpaced(n, -1.0, 1.0);
    Eigen::VectorXd solution = lower.triangularView<Eigen::Lower>().solve(rhs);
    lower.transpose().triangularView<Eigen::Upper>().solveInPlace(solution);
    EXPECT_LT((covariance * solution - rhs).norm() /
                  (covariance.norm() * solution.norm() + rhs.norm()),
              1e-14);
    lower = covariance;
    lower(n - 1, n - 1) = -1.0;
    EXPECT_FALSE(gpr::linalg::trainingCholeskyLower(lower));
}

TEST_F(TrainingProductTest, MissingRequestedLibraryIsAnError)
{
    EXPECT_THROW(gpr::linalg::configureTrainingProductLibrary(
                     "/nonexistent/gpr-training-product.so"),
                 std::runtime_error);
    EXPECT_EQ(gpr::linalg::trainingProductConfigured(), device);
}

TEST_F(TrainingProductTest, HssvdAppendPreservesCovarianceAndNoisySolve)
{
    constexpr int old_order = 384, added = 128, order = old_order + added;
    const Eigen::MatrixXd features = fixture(order, 137, 0.6);
    Eigen::MatrixXd covariance = features * features.transpose() / 137.0;
    covariance.diagonal().array() += 0.25;
    gpr::StableBasisND original, appended;
    original.factorizeKernel(covariance.topLeftCorner(old_order, old_order));
    ASSERT_EQ(original.rank(), old_order);
    ASSERT_TRUE(appended.factorizeKernelAppend(
        original, covariance.topRightCorner(old_order, added),
        covariance.bottomRightCorner(added, added)));
    ASSERT_EQ(appended.rank(), order);
    const Eigen::MatrixXd reconstructed = appended.reconstructKernel(true);
    ASSERT_EQ(reconstructed.rows(), order);
    ASSERT_EQ(reconstructed.cols(), order);
    EXPECT_LT((reconstructed - covariance).norm() / covariance.norm(), 1e-13);
    constexpr double noise = 0.03125;
    covariance.diagonal().array() += noise;
    const Eigen::VectorXd rhs = Eigen::VectorXd::LinSpaced(order, -1.0, 1.0);
    const Eigen::VectorXd solution = appended.solveNoisy(rhs, noise);
    EXPECT_LT((covariance * solution - rhs).norm() /
                  (covariance.norm() * solution.norm() + rhs.norm()),
              1e-14);
    const Eigen::VectorXd reference = covariance.llt().solve(rhs);
    EXPECT_LT((solution - reference).norm() / reference.norm(), 1e-11);
}

TEST_F(TrainingProductTest, HostGramMatchesEveryBitAcrossTileBudgets)
{
    using namespace gpr::linalg;
    configureTrainingProductLibrary("");
    struct RestoreBudget {
        int threads = tileThreadCount().load();
        ~RestoreBudget()
        {
            configureTileThreads(threads);
        }
    } restore;

    constexpr int n = 37;
    for (int k: {0, 1, 129}) {
        SCOPED_TRACE(k);
        Eigen::MatrixXd storage = fixture(n + 7, k, 0.4);
        // Without columns the storage is null, and a row offset from it is
        // undefined.
        if (k != 0)
            storage.bottomRows(7).setConstant(
                std::numeric_limits<double>::quiet_NaN());
        auto x = storage.topRows(n);
        if (k != 0) {
            x.topRows(4).setZero();
            x(0, 0) = std::numeric_limits<double>::denorm_min();
            x(1, 0) = -0.5;
        }
        if (k > 2) {
            const double a = 1.0 + 0x1p-52;
            x.row(2).head(3) << a, a, 0x1p-59;
            x.row(3).head(3) << a, -a, 0x1p-59;
        }
        Eigen::MatrixXd expected(n, n);
        for (int j = 0; j < n; ++j) {
            for (int i = 0; i < n; ++i) {
                ExactAccumulator<2> sum;
                for (int t = 0; t < k; ++t)
                    sum.addProduct(x(i, t), x(j, t));
                expected(i, j) = sum.value();
            }
        }
        if (k != 0) ASSERT_TRUE(std::signbit(expected(0, 1)));
        if (k > 2) ASSERT_EQ(expected(2, 3), 0x1p-118);
        auto check = [&](const Eigen::MatrixXd& result) {
            ASSERT_EQ(result.rows(), n);
            ASSERT_EQ(result.cols(), n);
            for (int i = 0; i < n * n; ++i) {
                ASSERT_EQ(std::bit_cast<std::uint64_t>(result(i)),
                          std::bit_cast<std::uint64_t>(expected(i)))
                    << "row " << i % n << " column " << i / n;
            }
        };
        for (int threads: {1, 4, 2, 8}) {
            SCOPED_TRACE(threads);
            configureTileThreads(threads);
            std::uint64_t missing = 999;
            check(certifiedTrainingGram(x, true, &missing));
            EXPECT_EQ(missing, k ? n * n : 0);
            std::array<Eigen::MatrixXd, 3> nested;
            parallelFor(nested.size(), [&](long index) {
                nested[index] = certifiedTrainingGram(x);
            });
            for (const auto& result: nested)
                check(result);
        }
    }
}

TEST_F(TrainingProductTest, CertifiedGramHandlesCancellationAndStridedViews)
{
    // Exact cancellation with nonzero TwoProd residuals: rows 0 and 1 have
    // dot product a*a - a*a + 2^-118 where a = 1 + 2^-52 has TwoProd residual
    // 2^-104, forcing rgsafemath_gram_filter_v1 to leave (0, 1) and (1, 0)
    // undecided for host ExactAccumulator<2> completion while certifying the
    // diagonal entries.
    const double a = 1.0 + std::ldexp(1.0, -52);
    const double tiny = std::ldexp(1.0, -59);
    const double exact_diag = 2.0 + std::ldexp(1.0, -50);
    const double exact_offdiag = std::ldexp(1.0, -118);
    Eigen::MatrixXd x_store = Eigen::MatrixXd::Constant(5, 3, 77.0);
    x_store(0, 0) = a;
    x_store(0, 1) = a;
    x_store(0, 2) = tiny;
    x_store(1, 0) = a;
    x_store(1, 1) = -a;
    x_store(1, 2) = tiny;
    const auto x_cancel = x_store.topRows(2);

    Eigen::MatrixXd out_store = Eigen::MatrixXd::Constant(5, 2, 19.0);
    auto out_cancel = out_store.topRows(2);
    std::uint64_t undecided = 999;
    if (gpr::linalg::trainingProductHasCertifiedGram()) {
        ASSERT_TRUE(gpr::linalg::tryCertifiedTrainingGram(x_cancel, out_cancel,
                                                          true, &undecided));
        EXPECT_EQ(undecided, 2u);
    } else {
        EXPECT_FALSE(gpr::linalg::tryCertifiedTrainingGram(x_cancel, out_cancel,
                                                           true, &undecided));
        out_cancel =
            gpr::linalg::certifiedTrainingGram(x_cancel, true, &undecided);
        EXPECT_EQ(undecided, 4u);
    }
    EXPECT_EQ(out_store.bottomRows(3).minCoeff(), 19.0);
    EXPECT_EQ(out_store.bottomRows(3).maxCoeff(), 19.0);
    EXPECT_DOUBLE_EQ(out_cancel(0, 0), exact_diag);
    EXPECT_DOUBLE_EQ(out_cancel(1, 1), exact_diag);
    EXPECT_DOUBLE_EQ(out_cancel(0, 1), exact_offdiag);
    EXPECT_DOUBLE_EQ(out_cancel(1, 0), exact_offdiag);

    // Well-conditioned strided Gram matches ExactAccumulator<2> bit-for-bit.
    const Eigen::MatrixXd f_store = fixture(20, 13, 0.3);
    const auto f = f_store.topRows(17);
    std::uint64_t f_undecided = 999;
    const Eigen::MatrixXd gram =
        gpr::linalg::certifiedTrainingGram(f, true, &f_undecided);
    ASSERT_EQ(gram.rows(), 17);
    ASSERT_EQ(gram.cols(), 17);
    for (int j = 0; j < 17; ++j) {
        for (int i = j; i < 17; ++i) {
            gpr::linalg::ExactAccumulator<2> ref;
            for (int t = 0; t < 13; ++t)
                ref.addProduct(f(i, t), f(j, t));
            EXPECT_DOUBLE_EQ(gram(i, j), ref.value());
            EXPECT_DOUBLE_EQ(gram(j, i), ref.value());
        }
    }

    // Empty k returns zero matrix; wrong output shape and aliasing throw.
    const Eigen::MatrixXd empty_k(4, 0);
    std::uint64_t empty_undecided = 7;
    const Eigen::MatrixXd zero_gram =
        gpr::linalg::certifiedTrainingGram(empty_k, true, &empty_undecided);
    EXPECT_EQ(zero_gram.rows(), 4);
    EXPECT_EQ(zero_gram.cols(), 4);
    EXPECT_EQ(zero_gram.norm(), 0.0);
    EXPECT_EQ(empty_undecided, 0u);

    Eigen::MatrixXd bad_out(3, 2);
    EXPECT_THROW(gpr::linalg::tryCertifiedTrainingGram(x_cancel, bad_out, true),
                 std::invalid_argument);
    Eigen::MatrixXd sq = fixture(3, 3, 0.9);
    EXPECT_THROW(gpr::linalg::tryCertifiedTrainingGram(sq, sq, true),
                 std::invalid_argument);
}
}  // namespace
