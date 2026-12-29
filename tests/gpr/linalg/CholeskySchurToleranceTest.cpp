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
#include <memory>
#include <stdexcept>
#include <vector>

#include "../../../gpr/linalg/BackendContext.h"
#include "../../../gpr/linalg/ExactSchur.h"
#include "../../../gpr/ml/ConditionalPosterior.h"
#ifdef GPR_LINALG_KOKKOS
#include <memory>

#include "../../../gpr/linalg/KokkosBackend.h"
#include "../../../gpr/linalg/linop/CovarianceSolver.h"
#endif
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

// Columns b of size 3e2, whose prior is the nearest binary64 above
// |L^-1 b|^2 at 80 digits: the exact Schur complement is positive and at most
// one ulp of the prior.
void fillColumns(IllConditionedSchur& result, SplitMix& random,
                 Eigen::Index columns)
{
    const Eigen::Index order = result.factor.rows();
    result.cross.resize(order, columns);
    result.prior.resize(columns);
    for (Eigen::Index c = 0; c < columns; ++c)
        for (Eigen::Index i = 0; i < order; ++i)
            result.cross(i, c) = 3.0e2 * random.uniform();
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
}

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
    fillColumns(result, random, columns);
    return result;
}

constexpr double kEps = std::numeric_limits<double>::epsilon();

double conditionOfGram(const Eigen::MatrixXd& factor)
{
    const Eigen::MatrixXd gram = factor * factor.transpose();
    const Eigen::JacobiSVD<Eigen::MatrixXd> svd(gram);
    return svd.singularValues()(0) /
           svd.singularValues()(svd.singularValues().size() - 1);
}

// prior - |w|^2 summed exactly over the whitened columns a backend returned:
// the value the fixed-ulp check saw.
Eigen::VectorXd roundedSchurDiagonal(const Eigen::MatrixXd& whitened,
                                     const Eigen::VectorXd& prior)
{
    Eigen::VectorXd raw(whitened.cols());
    for (Eigen::Index c = 0; c < raw.size(); ++c) {
        gpr::linalg::ExactSum sum;
        sum.add(prior(c));
        for (Eigen::Index r = 0; r < whitened.rows(); ++r)
            sum.addProduct(-whitened(r, c), whitened(r, c));
        raw(c) = sum.value();
    }
    return raw;
}

Eigen::VectorXd roundedSchurDiagonal(const IllConditionedSchur& data,
                                     gpr::linalg::BackendContext& backend)
{
    return roundedSchurDiagonal(
        backend.forward_solve_mat(data.factor, data.cross), data.prior);
}

Eigen::VectorXd roundedSchurDiagonal(const IllConditionedSchur& data)
{
    gpr::linalg::BackendContext backend;
    return roundedSchurDiagonal(data, backend);
}

std::vector<Eigen::Index> columnsPastFourUlps(const Eigen::VectorXd& raw,
                                              const Eigen::VectorXd& prior)
{
    std::vector<Eigen::Index> columns;
    for (Eigen::Index c = 0; c < raw.size(); ++c)
        if (raw(c) < -4.0 * kEps * prior(c)) columns.push_back(c);
    return columns;
}

// Order 16, factor condition 650: K = L L^T has condition number near 9.3e5,
// and the columns have priors near 5e9 with an exact Schur complement of
// about one ulp. Some columns solve to a rounded result below -4 eps prior.
// The rounding of a substitution depends on the backend's summation order
// (and, distributed, on the block size), so the seed is the first whose
// columns reach it on the backend given.
IllConditionedSchur findIllConditionedCase(gpr::linalg::BackendContext& backend)
{
    for (std::uint64_t seed = 5; seed < 45; ++seed) {
        IllConditionedSchur candidate = makeCase(16, 6000, 650.0, seed);
        if (!columnsPastFourUlps(roundedSchurDiagonal(candidate, backend),
                                 candidate.prior)
                 .empty())
            return candidate;
    }
    throw std::runtime_error(
        "no seed reaches a rounded Schur complement past four ulps");
}

// Order 16, factor condition 650: K = L L^T has condition number near 9.3e5,
// and the columns have priors near 5e9 with an exact Schur complement of
// about one ulp. Some columns solve to a rounded result below -4 eps prior.
const IllConditionedSchur& illConditionedCase()
{
    static const IllConditionedSchur data = [] {
        gpr::linalg::BackendContext backend;
        return findIllConditionedCase(backend);
    }();
    return data;
}

// The columns of the case whose rounded Schur complement the backend solve
// drives past four ulps, and a few that it does not. Only the distributed
// tests call it; a build with neither ScaLAPACK nor SLATE must not keep the
// definition (both of those backends define GPR_LINALG_SCALAPACK).
#if defined(GPR_LINALG_SCALAPACK) || defined(GPR_LINALG_SLATE)
IllConditionedSchur subsetOfCase(const IllConditionedSchur& all,
                                 const std::vector<Eigen::Index>& hits,
                                 Eigen::Index extra)
{
    std::vector<Eigen::Index> columns = hits;
    for (Eigen::Index c = 0; c < extra; ++c)
        columns.push_back(c);
    IllConditionedSchur subset;
    subset.factor = all.factor;
    subset.cross.resize(all.cross.rows(), columns.size());
    subset.prior.resize(columns.size());
    subset.exact.resize(columns.size());
    for (std::size_t i = 0; i < columns.size(); ++i) {
        subset.cross.col(i) = all.cross.col(columns[i]);
        subset.prior(i) = all.prior(columns[i]);
        subset.exact(i) = all.exact(columns[i]);
    }
    return subset;
}
#endif

TEST(CholeskySchurTolerance, TraceRoundsAfterCancellation)
{
    gpr::linalg::BackendContext backend;
    Eigen::MatrixXd a(3, 1), b = Eigen::MatrixXd::Ones(3, 1);
    a << 0x1p54, 1.0, -0x1p54;
    EXPECT_EQ(backend.trace_product(a, b), 1.0);

    // Rounding each product before summation would discard the residual.
    a << 1.0 + 0x1p-27, -1.0, 0.0;
    b(0) = 1.0 - 0x1p-27;
    EXPECT_EQ(backend.trace_product(a, b), -0x1p-54);
}

TEST(CholeskySchurTolerance, TraceRejectsDifferentShapesWithEqualSize)
{
    gpr::linalg::BackendContext backend;
    const Eigen::MatrixXd a = Eigen::MatrixXd::Ones(2, 3);
    const Eigen::MatrixXd b = a.transpose();
    EXPECT_THROW((void)backend.trace_product(a, b), std::invalid_argument);
    const Eigen::MatrixXd empty(0, 3);
    EXPECT_EQ(backend.trace_product(empty, empty), 0.0);
    EXPECT_EQ(backend.trace_product(a, a), 6.0);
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
        EXPECT_THROW((void)backend.bordered_cholesky_diagonal(
                         data.factor, data.cross, prior),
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
    EXPECT_THROW((void)backend.bordered_cholesky_diagonal(factor, cross, prior),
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

TEST(CholeskySchurTolerance, ABoundOfOneOrMoreCertifiesNoDigit)
{
    // With a + b below one the closed form can still reach one: here
    // b is 0.5 and the bound is 2, so the factor has no certified digit.
    const double delta = 1.29e-7;
    Eigen::MatrixXd factor = Eigen::MatrixXd::Identity(3, 3);
    factor(2, 2) = delta;
    const double nu = factor.norm() / delta;
    const double u = 0.5 * kEps;
    const double gamma_m = 3.0 * u / (1.0 - 3.0 * u);
    const double gamma_m1 = 4.0 * u / (1.0 - 4.0 * u);
    const double a = gamma_m * 3.0 * nu;
    const double b = gamma_m1 * 9.0 * nu * nu;
    ASSERT_LT(a + b, 1.0);
    ASSERT_GE((a * (2.0 + a) + b) / ((1.0 - a - b) * (1.0 - a - b)), 1.0);
    EXPECT_TRUE(std::isinf(gpr::linalg::choleskySchurRelativeError(
        3, factor.norm(), 1.0 / delta)));
    EXPECT_TRUE(
        std::isinf(gpr::linalg::denseCholeskySchurRelativeError(factor)));

    // A negative Schur complement of this factor is not clamped.
    const StableScope stable(true);
    gpr::linalg::BackendContext backend;
    Eigen::MatrixXd cross(3, 1);
    cross << 1.0, 2.0, 3.0 * delta;
    Eigen::MatrixXd whitened = cross;
    factor.triangularView<Eigen::Lower>().solveInPlace(whitened);
    Eigen::VectorXd prior(1);
    prior << whitened.squaredNorm() * (1.0 - 1.0e-9);
    EXPECT_THROW((void)backend.bordered_cholesky_diagonal(factor, cross, prior),
                 StableVarianceError);
}

TEST(CholeskySchurTolerance, AnAllowanceOfOneOrMoreClampsNothing)
{
    for (const double allowance: {1.0, 2.0, 1.0e6}) {
        double variance = -1.0e-3;
        EXPECT_FALSE(gpr::linalg::acceptStablePosteriorVariance(variance, 1.0,
                                                                allowance))
            << allowance;
        EXPECT_EQ(variance, -1.0e-3);
    }
    double variance = -1.0e-3;
    EXPECT_TRUE(gpr::linalg::acceptStablePosteriorVariance(variance, 1.0, 0.5));
    EXPECT_EQ(variance, 0.0);
    // A value that needs no clamp does not depend on the allowance.
    variance = 0.25;
    EXPECT_TRUE(gpr::linalg::acceptStablePosteriorVariance(variance, 1.0, 2.0));
    EXPECT_EQ(variance, 0.25);
}

// The Gram matrix of the ill-conditioned factor, conditioned through the
// active-kernel posterior, whose lower factor is the one the Cholesky of that
// matrix returns.
struct ConditionalCase {
    IllConditionedSchur data;
    std::unique_ptr<gpr::ConditionalPosterior> posterior;
    Eigen::MatrixXd cross;
};

ConditionalCase conditionalCase(std::uint64_t seed = 1,
                                double condition = 650.0)
{
    const Eigen::Index order = 16;
    SplitMix random(seed);
    Eigen::MatrixXd factor = Eigen::MatrixXd::Zero(order, order);
    for (Eigen::Index i = 0; i < order; ++i) {
        factor(i, i) =
            std::pow(condition, -static_cast<double>(i) / (order - 1));
        for (Eigen::Index j = 0; j < i; ++j)
            factor(i, j) = 0.3 * factor(j, j) * random.uniform();
    }
    const Eigen::MatrixXd gram = factor * factor.transpose();
    ConditionalCase result;
    result.data.factor = Eigen::LLT<Eigen::MatrixXd>(gram).matrixL();
    fillColumns(result.data, random, 6000);
    result.posterior = std::make_unique<gpr::ConditionalPosterior>(
        gram, Eigen::VectorXd::Zero(order), Eigen::VectorXd::Zero(order));
    if (!result.posterior->condition(Eigen::MatrixXd::Zero(order, order)))
        throw std::runtime_error("the Gram matrix did not factor");
    result.cross = result.data.cross.transpose();
    return result;
}

TEST(CholeskySchurTolerance, TheConditionalPosteriorUsesTheFactorAllowance)
{
    // Scalar Eigen's summation order replaces packet order in the
    // substitution. Seed 1 at condition 650, the packet-order case, no
    // longer rounds a column past four ulps. Seed 2 at condition 1200
    // still does. The four-ulp check is unchanged.
    const ConditionalCase c = conditionalCase(2, 1200.0);
    const Eigen::VectorXd raw = roundedSchurDiagonal(
        c.posterior->whitenPredictionCrossCovariance(c.cross), c.data.prior);
    ASSERT_FALSE(columnsPastFourUlps(raw, c.data.prior).empty())
        << "the case no longer reaches the rounded solve error it exists for";
    const double relative = c.posterior->schurRelativeError();
    EXPECT_GT(relative, 4.0 * kEps);
    EXPECT_LT(relative, 1.0);

    const StableScope stable(true);
    Eigen::VectorXd variance;
    ASSERT_NO_THROW(variance =
                        c.posterior->predictVariance(c.data.prior, c.cross));
    for (Eigen::Index i = 0; i < variance.size(); ++i) {
        EXPECT_GE(variance(i), 0.0);
        EXPECT_LE(std::abs(variance(i) - c.data.exact(i)),
                  relative * c.data.prior(i));
    }
    const Eigen::VectorXd negative = c.data.prior * (1.0 - 1.0e-3);
    EXPECT_THROW((void)c.posterior->predictVariance(negative, c.cross),
                 StableVarianceError);
}

TEST(CholeskySchurTolerance, TheConditionalPosteriorIsUnchangedWithStableOff)
{
    const ConditionalCase c = conditionalCase();
    ASSERT_FALSE(gpr::linalg::stablePosteriorVarianceEnabled());
    const Eigen::MatrixXd solved =
        c.posterior->whitenPredictionCrossCovariance(c.cross);
    const Eigen::VectorXd negative = c.data.prior * (1.0 - 1.0e-3);
    Eigen::VectorXd variance;
    ASSERT_NO_THROW(variance = c.posterior->predictVariance(negative, c.cross));
    const Eigen::VectorXd old_formula =
        negative - solved.colwise().squaredNorm().transpose();
    ASSERT_EQ(variance.size(), old_formula.size());
    for (Eigen::Index i = 0; i < variance.size(); ++i)
        EXPECT_EQ(variance(i), old_formula(i)) << i;
    EXPECT_LT(variance.minCoeff(), 0.0);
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

#ifdef GPR_LINALG_SCALAPACK
// The full joint covariance reads the same distributed solve as the diagonal,
// and must give the same allowance for the same factor.
TEST(CholeskySchurTolerance, TheJointDistributedCovarianceUsesTheSameAllowance)
{
    // The block size sets the order of the substitution, so it is fixed
    // before the case is measured and before the joint form runs.
    gpr::linalg::BackendContext backend;
    auto& state = backend.distributed();
    state.configure(4, 0);
    state.initialize();
    const IllConditionedSchur all = findIllConditionedCase(backend);
    const std::vector<Eigen::Index> hits =
        columnsPastFourUlps(roundedSchurDiagonal(all, backend), all.prior);
    ASSERT_FALSE(hits.empty());
    const IllConditionedSchur data = subsetOfCase(all, hits, 8);
    ASSERT_FALSE(
        columnsPastFourUlps(roundedSchurDiagonal(data, backend), data.prior)
            .empty())
        << "the case no longer reaches the rounded solve error it exists for";

    const StableScope stable(true);
    const int rows = static_cast<int>(data.cross.rows());
    const int columns = static_cast<int>(data.cross.cols());
    const auto joint = [&](const Eigen::VectorXd& prior,
                           Eigen::VectorXd& diag) {
        int descriptor[9];
        std::vector<double> buffer =
            state.scatter(data.cross, rows, columns, descriptor);
        return backend.forward_solve_mat_bilinear_distributed(
            data.factor, std::move(buffer), descriptor, rows, columns, &prior,
            &diag);
    };
    Eigen::VectorXd diagonal;
    ASSERT_NO_THROW(joint(data.prior, diagonal));
    ASSERT_EQ(diagonal.size(), data.exact.size());
    const double relative =
        gpr::linalg::denseCholeskySchurRelativeError(data.factor);
    for (Eigen::Index c = 0; c < diagonal.size(); ++c) {
        EXPECT_GE(diagonal(c), 0.0);
        EXPECT_LE(std::abs(diagonal(c) - data.exact(c)),
                  relative * data.prior(c));
    }

    // A Schur complement negative by far more than the bound still raises on
    // every rank.
    const Eigen::VectorXd negative = data.prior * (1.0 - 1.0e-3);
    Eigen::VectorXd rejected;
    EXPECT_THROW((void)joint(negative, rejected), StableVarianceError);
}
#endif

#ifdef GPR_LINALG_KOKKOS
// A resident factor has no host copy, so its allowance comes from the
// device: ||L||_F reduced there and ||L^-1||_1 from its own solves.
TEST(CholeskySchurTolerance, AResidentFactorGetsTheHostAllowance)
{
    const IllConditionedSchur& data = illConditionedCase();
    const auto resident =
        std::make_shared<const gpr::linalg::KokkosFactor>(data.factor);
    const double host =
        gpr::linalg::denseCholeskySchurRelativeError(data.factor);
    const double device = resident->schurRelativeError();
    EXPECT_GT(device, 4.0 * kEps);
    EXPECT_NEAR(device, host, 1.0e-6 * host);

    const Eigen::VectorXd raw =
        roundedSchurDiagonal(resident->forward(data.cross), data.prior);
    ASSERT_FALSE(columnsPastFourUlps(raw, data.prior).empty())
        << "the case no longer reaches the rounded solve error it exists for";

    const StableScope stable(true);
    gpr::linalg::BackendContext backend;
    const gpr::EigenMatrix no_host_factor;
    const gpr::linalg::linop::DenseCholeskySolver solver(
        backend, no_host_factor, nullptr, resident);
    Eigen::VectorXd diagonal;
    ASSERT_NO_THROW(
        diagonal = solver.posteriorVarianceDiagonal(data.cross, data.prior));
    for (Eigen::Index c = 0; c < diagonal.size(); ++c) {
        EXPECT_GE(diagonal(c), 0.0);
        EXPECT_LE(std::abs(diagonal(c) - data.exact(c)),
                  device * data.prior(c));
    }
    EXPECT_THROW(
        (void)solver.posteriorVarianceDiagonal(
            data.cross.leftCols(200), data.prior.head(200) * (1.0 - 1.0e-3)),
        StableVarianceError);
}
#endif

// ScaLAPACK leaves the subset factor empty on the host and caches it.
// denseCholeskySchurRelativeError of that matrix is +inf, and
// borderedCholeskyDiagonal then allows only four ulps. The subset path
// has to read the backend cache instead. The cache here is a fake backend
// with the same method, so the contract does not need a distributed factor.
TEST(CholeskySchurTolerance, EmptySubsetFactorReadsTheBackendCache)
{
    struct FakeBackend {
        mutable int calls = 0;
        mutable int order = -1;
        double cached_factor_schur_relative_error(int m) const
        {
            ++calls;
            order = m;
            return 1.0e-8;
        }
    };
    FakeBackend backend;
    const Eigen::MatrixXd empty;
    const double cached =
        gpr::linalg::subsetFactorSchurRelativeError(backend, empty, 11);
    EXPECT_EQ(backend.calls, 1);
    EXPECT_EQ(backend.order, 11);
    EXPECT_DOUBLE_EQ(cached, 1.0e-8);
    EXPECT_FALSE(std::isinf(cached));

    Eigen::MatrixXd factor = Eigen::MatrixXd::Identity(4, 4);
    factor(1, 0) = 0.25;
    const double dense =
        gpr::linalg::subsetFactorSchurRelativeError(backend, factor, 4);
    EXPECT_EQ(backend.calls, 1);
    EXPECT_DOUBLE_EQ(dense,
                     gpr::linalg::denseCholeskySchurRelativeError(factor));

    // Twenty ulps under the prior is inside the cached allowance and outside
    // the four-ulp fallback the empty host factor used to select.
    const StableScope stable(true);
    Eigen::VectorXd prior(1);
    prior << 1.0;
    Eigen::MatrixXd whitened(1, 1);
    const double twenty = 20.0 * std::numeric_limits<double>::epsilon();
    whitened(0, 0) = std::sqrt(1.0 + twenty);
    Eigen::VectorXd diagonal;
    ASSERT_NO_THROW(diagonal = gpr::linalg::borderedCholeskyDiagonalWith(
                        prior, whitened, [&] { return cached; }));
    EXPECT_EQ(diagonal(0), 0.0);
    EXPECT_THROW(
        (void)gpr::linalg::borderedCholeskyDiagonal(prior, whitened, empty),
        StableVarianceError);
}

}  // namespace
