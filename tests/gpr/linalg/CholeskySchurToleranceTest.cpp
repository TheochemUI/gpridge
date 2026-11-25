// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

// The stable Schur diagonal checks the rounded result of a triangular solve.
// The allowance for a negative value is the forward error of that solve, which
// grows with the conditioning of the factor, not a fixed number of ulps.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <cstdint>
#include <limits>
#include <vector>

#include "../../../gpr/linalg/BackendContext.h"
#include "../../../gpr/linalg/ExactSchur.h"
#include "../ml/gp/MpmathPosteriorVariance.h"

namespace {

using gpr::linalg::StableVarianceError;

class StableScope {
public:
    explicit StableScope(bool enabled)
        : previous_(gpr::linalg::stablePosteriorVarianceEnabled())
    {
        gpr::linalg::configureStablePosteriorVariance(enabled);
    }
    ~StableScope()
    {
        gpr::linalg::configureStablePosteriorVariance(previous_);
    }
    StableScope(const StableScope&) = delete;
    StableScope& operator=(const StableScope&) = delete;

private:
    bool previous_;
};

class SplitMix {
public:
    explicit SplitMix(std::uint64_t seed) : state_(seed) { }
    double uniform()
    {
        state_ += 0x9E3779B97F4A7C15ULL;
        std::uint64_t z = state_;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        z ^= z >> 31;
        return static_cast<double>(z >> 11) * 0x1.0p-53 * 2.0 - 1.0;
    }

private:
    std::uint64_t state_;
};

struct IllConditionedSchur {
    Eigen::MatrixXd factor;
    Eigen::MatrixXd cross;
    Eigen::VectorXd prior;
    Eigen::VectorXd exact;
};

// A lower factor whose Gram matrix has condition number about 8.8e5, and
// columns b whose exact Schur complement prior - |L^-1 b|^2 is one ulp of a
// prior near 1e9.
IllConditionedSchur makeCase(Eigen::Index order, Eigen::Index columns,
                             double factor_condition, std::uint64_t seed)
{
    SplitMix random(seed);
    IllConditionedSchur result;
    result.factor = Eigen::MatrixXd::Zero(order, order);
    for (Eigen::Index i = 0; i < order; ++i) {
        result.factor(i, i) =
            std::pow(factor_condition, -static_cast<double>(i) / (order - 1));
        for (Eigen::Index j = 0; j < i; ++j)
            result.factor(i, j) = 0.3 * result.factor(j, j) * random.uniform();
    }
    result.cross.resize(order, columns);
    result.prior.resize(columns);
    for (Eigen::Index c = 0; c < columns; ++c)
        for (Eigen::Index i = 0; i < order; ++i)
            result.cross(i, c) = 3.0e2 * random.uniform();
    // The nearest binary64 prior to |L^-1 b|^2, then the next one up when
    // that rounds below the exact value: the exact Schur complement is
    // positive and at most one ulp of the prior.
    const Eigen::VectorXd negative_norm = mpmathCholeskyPosteriorVariance(
        result.factor, result.cross, Eigen::VectorXd::Zero(columns));
    result.prior = -negative_norm;
    const Eigen::VectorXd base = mpmathCholeskyPosteriorVariance(
        result.factor, result.cross, result.prior);
    for (Eigen::Index c = 0; c < columns; ++c)
        if (base(c) < 0.0)
            result.prior(c) = std::nextafter(
                result.prior(c), std::numeric_limits<double>::infinity());
    result.exact = mpmathCholeskyPosteriorVariance(result.factor, result.cross,
                                                   result.prior);
    return result;
}

constexpr double kEps = std::numeric_limits<double>::epsilon();

// Order 16, factor condition 650: K = L L^T has condition number near 9.3e5,
// and the columns have priors near 5e9 with an exact Schur complement of
// about one ulp. Some columns solve to a rounded result below -4 eps prior.
const IllConditionedSchur& illConditionedCase()
{
    static const IllConditionedSchur data = makeCase(16, 6000, 650.0, 5);
    return data;
}

double conditionOfGram(const Eigen::MatrixXd& factor)
{
    const Eigen::MatrixXd gram = factor * factor.transpose();
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(gram);
    return svd.singularValues()(0) /
           svd.singularValues()(svd.singularValues().size() - 1);
}

// The rounded Schur diagonal the fixed-ulp check saw: prior - |L^-1 b|^2
// summed exactly over the solve the backend returns.
Eigen::VectorXd roundedSchurDiagonal(const IllConditionedSchur& data)
{
    gpr::linalg::BackendContext backend;
    const Eigen::MatrixXd whitened =
        backend.forward_solve_mat(data.factor, data.cross);
    Eigen::VectorXd raw(data.cross.cols());
    for (Eigen::Index c = 0; c < raw.size(); ++c) {
        gpr::linalg::ExactSum sum;
        sum.add(data.prior(c));
        for (Eigen::Index r = 0; r < whitened.rows(); ++r)
            sum.addProduct(-whitened(r, c), whitened(r, c));
        raw(c) = sum.value();
    }
    return raw;
}

TEST(CholeskySchurTolerance, IllConditionedSolveRoundoffIsNotANegativeVariance)
{
    const IllConditionedSchur& data = illConditionedCase();
    const double condition = conditionOfGram(data.factor);
    EXPECT_GT(condition, 8.0e5);
    EXPECT_LT(condition, 1.2e6);
    EXPECT_GE(data.exact.minCoeff(), 0.0);

    const Eigen::VectorXd raw = roundedSchurDiagonal(data);
    int beyond_four_ulps = 0;
    for (Eigen::Index c = 0; c < raw.size(); ++c) {
        double copy = raw(c);
        if (raw(c) < -4.0 * kEps * data.prior(c)) {
            ++beyond_four_ulps;
            // The fixed allowance refuses a column whose exact Schur
            // complement is nonnegative.
            EXPECT_FALSE(gpr::linalg::acceptStablePosteriorVariance(
                copy, data.prior(c)));
            EXPECT_GE(data.exact(c), 0.0);
        }
    }
    ASSERT_GT(beyond_four_ulps, 0)
        << "the case no longer reaches the rounded solve error it exists for";

    const double relative =
        gpr::linalg::denseCholeskySchurRelativeError(data.factor);
    EXPECT_GT(relative, 4.0 * kEps);
    EXPECT_LT(relative, 1.0e-5);

    const StableScope stable(true);
    gpr::linalg::BackendContext backend;
    Eigen::VectorXd diagonal;
    ASSERT_NO_THROW(diagonal = backend.bordered_cholesky_diagonal(
                        data.factor, data.cross, data.prior));
    ASSERT_EQ(diagonal.size(), data.exact.size());
    for (Eigen::Index c = 0; c < diagonal.size(); ++c) {
        EXPECT_TRUE(std::isfinite(diagonal(c)));
        EXPECT_GE(diagonal(c), 0.0);
        EXPECT_LE(std::abs(diagonal(c) - data.exact(c)),
                  relative * data.prior(c));
    }
}

TEST(CholeskySchurTolerance, ANegativeSchurComplementBeyondTheBoundStillThrows)
{
    const IllConditionedSchur& all = illConditionedCase();
    IllConditionedSchur data;
    data.factor = all.factor;
    data.cross = all.cross.leftCols(200);
    data.prior = all.prior.head(200);
    const double relative =
        gpr::linalg::denseCholeskySchurRelativeError(data.factor);
    const StableScope stable(true);
    gpr::linalg::BackendContext backend;
    // The exact Schur complement is -scale * prior: negative by far more than
    // the solve can round, at 20 times the bound and at 1e-3 of the prior.
    for (const double scale: {20.0 * relative, 1.0e-3}) {
        Eigen::VectorXd prior = data.prior * (1.0 - scale);
        const Eigen::VectorXd exact =
            mpmathCholeskyPosteriorVariance(data.factor, data.cross, prior);
        ASSERT_LT(exact.maxCoeff(), 0.0);
        EXPECT_THROW(
            backend.bordered_cholesky_diagonal(data.factor, data.cross, prior),
            StableVarianceError);
    }
}

TEST(CholeskySchurTolerance, AWellConditionedFactorKeepsATightAllowance)
{
    Eigen::MatrixXd factor = Eigen::MatrixXd::Identity(4, 4);
    factor(1, 0) = 0.25;
    factor(3, 2) = -0.5;
    Eigen::MatrixXd cross(4, 1);
    cross << 1.0, 2.0, 3.0, 4.0;
    Eigen::MatrixXd whitened = cross;
    factor.triangularView<Eigen::Lower>().solveInPlace(whitened);
    const double norm = whitened.squaredNorm();
    const double relative =
        gpr::linalg::denseCholeskySchurRelativeError(factor);
    EXPECT_LT(relative, 1.0e-12);
    const StableScope stable(true);
    gpr::linalg::BackendContext backend;
    Eigen::VectorXd prior(1);
    prior << norm * (1.0 - 1.0e-9);
    EXPECT_THROW(backend.bordered_cholesky_diagonal(factor, cross, prior),
                 StableVarianceError);
    prior << norm;
    const Eigen::VectorXd diagonal =
        backend.bordered_cholesky_diagonal(factor, cross, prior);
    EXPECT_GE(diagonal(0), 0.0);
    EXPECT_LT(diagonal(0), 1.0e-12 * norm);
}

TEST(CholeskySchurTolerance, ASingularFactorCertifiesNoNegativeValue)
{
    Eigen::MatrixXd factor = Eigen::MatrixXd::Identity(3, 3);
    factor(2, 2) = 0.0;
    EXPECT_TRUE(
        std::isinf(gpr::linalg::denseCholeskySchurRelativeError(factor)));
    double variance = -1.0e-300;
    EXPECT_FALSE(gpr::linalg::acceptStablePosteriorVariance(
        variance, 1.0, std::numeric_limits<double>::infinity()));
    EXPECT_FALSE(gpr::linalg::acceptStablePosteriorVariance(
        variance, 1.0, std::numeric_limits<double>::quiet_NaN()));
    variance = 0.5;
    EXPECT_TRUE(gpr::linalg::acceptStablePosteriorVariance(
        variance, 1.0, std::numeric_limits<double>::infinity()));
}

TEST(CholeskySchurTolerance, TheBoundGrowsWithTheConditioningOfTheFactor)
{
    double previous = 0.0;
    for (const double inverse_norm: {1.0, 1.0e2, 1.0e3, 1.0e4}) {
        const double bound =
            gpr::linalg::choleskySchurRelativeError(50, 7.0, inverse_norm);
        EXPECT_GT(bound, previous);
        previous = bound;
    }
    EXPECT_TRUE(
        std::isinf(gpr::linalg::choleskySchurRelativeError(50, 7.0, 1.0e9)));
    EXPECT_TRUE(std::isinf(gpr::linalg::choleskySchurRelativeError(
        50, 7.0, std::numeric_limits<double>::infinity())));
}

TEST(CholeskySchurTolerance, TheInverseNormEstimateIsAClosedLowerBound)
{
    const IllConditionedSchur& data = illConditionedCase();
    const Eigen::MatrixXd inverse =
        data.factor.triangularView<Eigen::Lower>().solve(
            Eigen::MatrixXd::Identity(16, 16));
    const double exact = inverse.cwiseAbs().colwise().sum().maxCoeff();
    const double estimate = gpr::linalg::estimateLowerInverseNorm1(
        16,
        [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
            return data.factor.triangularView<Eigen::Lower>().solve(v);
        },
        [&](const Eigen::VectorXd& v) -> Eigen::VectorXd {
            return data.factor.transpose().triangularView<Eigen::Upper>().solve(
                v);
        });
    EXPECT_LE(estimate, exact * (1.0 + 1.0e-12));
    EXPECT_GE(estimate, exact / 3.0);
}

TEST(CholeskySchurTolerance, TheDefaultPathIsUnchangedWithStableVarianceOff)
{
    const IllConditionedSchur& data = illConditionedCase();
    ASSERT_FALSE(gpr::linalg::stablePosteriorVarianceEnabled());
    gpr::linalg::BackendContext backend;
    const Eigen::VectorXd diagonal =
        backend.bordered_cholesky_diagonal(data.factor, data.cross, data.prior);
    const Eigen::MatrixXd whitened =
        backend.forward_solve_mat(data.factor, data.cross);
    const Eigen::VectorXd plain =
        data.prior - whitened.colwise().squaredNorm().transpose();
    ASSERT_EQ(diagonal.size(), plain.size());
    for (Eigen::Index c = 0; c < plain.size(); ++c)
        EXPECT_NEAR(diagonal(c), plain(c), 8.0 * kEps * data.prior(c));
}

}  // namespace
