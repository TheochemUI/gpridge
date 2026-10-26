#include <gtest/gtest.h>

#include <cmath>
#include <limits>
#include <stdexcept>

#include "gpr/quantum/GaussianPolynomial.h"

namespace gpr::quantum::tests {
namespace {
void expectCovered(const GaussianMoment& moment, long double exact)
{
    EXPECT_LE(std::abs(moment.value - exact), moment.absoluteRoundoffBound);
    EXPECT_GE(moment.absoluteRoundoffBound, 0);
}

long double evenMoment(unsigned degree, long double variance)
{
    if (degree % 2) return 0;
    long double result = 1;
    for (unsigned i = 1; i < degree; i += 2)
        result *= i * variance;
    return result;
}

SparsePolynomial affineCube(const Eigen::Vector2d& v, long double offset)
{
    const long double x = v[0], y = v[1], c = offset;
    return {{c * c * c, {0, 0}},     {3 * c * c * x, {1, 0}},
            {3 * c * c * y, {0, 1}}, {3 * c * x * x, {2, 0}},
            {6 * c * x * y, {1, 1}}, {3 * c * y * y, {0, 2}},
            {x * x * x, {3, 0}},     {3 * x * x * y, {2, 1}},
            {3 * x * y * y, {1, 2}}, {y * y * y, {0, 3}}};
}
}  // namespace

TEST(GaussianPolynomial, IndependentUnivariateMomentsThroughDegreeSix)
{
    GaussianLaw law{Eigen::VectorXd::Zero(1),
                    2 * Eigen::MatrixXd::Identity(1, 1)};
    for (unsigned degree = 0; degree <= 6; ++degree) {
        SCOPED_TRACE(degree);
        const auto result = evaluateGaussianPolynomial(law, {{1, {degree}}});
        expectCovered(result.first, evenMoment(degree, 2));
        expectCovered(result.second, evenMoment(2 * degree, 2));
    }
}

TEST(GaussianPolynomial, NoncentralCubicHasIndependentSixthMoment)
{
    GaussianLaw law{Eigen::VectorXd::Constant(1, 2),
                    .5 * Eigen::MatrixXd::Identity(1, 1)};
    const auto result = evaluateGaussianPolynomial(law, {{1, {3}}});
    expectCovered(result.first, 11);
    expectCovered(result.second, 230.875L);
}

TEST(GaussianPolynomial, CorrelatedRankOneRetainsEveryCoordinate)
{
    Eigen::Vector4d mean;
    mean << 1, 2, 3, 4;
    Eigen::Vector4d slope;
    slope << 2, -1, .5, 3;
    const GaussianLaw law{mean, .25 * slope * slope.transpose()};
    const auto result = evaluateGaussianPolynomial(law, {{1, {1, 1, 0, 1}}});
    // The polynomial is 8+18z+z^2-6z^3 with Var(z)=1/4.
    expectCovered(result.first, 8.25L);
    expectCovered(result.second, 117.125L);
    EXPECT_TRUE(result.covarianceHasArithmeticUnresolvedEigenvalues);
}

TEST(GaussianPolynomial,
     IndependentChannelsFactorWithoutDiscardingSmallVariance)
{
    GaussianLaw law{Eigen::VectorXd::Zero(3), Eigen::MatrixXd::Zero(3, 3)};
    law.covariance.diagonal() << 1e-20, 2, 3;
    const auto result = evaluateGaussianPolynomial(law, {{1, {2, 2, 0}}});
    const long double small = static_cast<long double>(law.covariance(0, 0));
    expectCovered(result.first, 2 * small);
    expectCovered(result.second, 36 * small * small);
    EXPECT_GT(result.first.value, 0);
    EXPECT_TRUE(result.covarianceHasArithmeticUnresolvedEigenvalues);
}

TEST(GaussianPolynomial, ZeroCovarianceIsDeterministicInArbitraryDimension)
{
    GaussianLaw law{Eigen::VectorXd::Constant(7, 2),
                    Eigen::MatrixXd::Zero(7, 7)};
    const SparsePolynomial polynomial{{3, {0, 0, 0, 0, 0, 0, 0}},
                                      {-2, {1, 0, 0, 0, 0, 0, 0}},
                                      {5, {0, 0, 0, 0, 0, 1, 1}}};
    const auto result = evaluateGaussianPolynomial(law, polynomial);
    expectCovered(result.first, 19);
    expectCovered(result.second, 361);
    EXPECT_FALSE(result.covarianceHasArithmeticUnresolvedEigenvalues);
}

TEST(GaussianPolynomial, SparsePolynomialMatchesIndependentGaussianQuadrature)
{
    GaussianLaw law{Eigen::VectorXd::Constant(1, 1),
                    2 * Eigen::MatrixXd::Identity(1, 1)};
    const auto result =
        evaluateGaussianPolynomial(law, {{1, {0}}, {-2, {1}}, {3, {2}}});
    long double first = 0, second = 0;
    const long double nodes[] = {-std::sqrt(3.L), 0, std::sqrt(3.L)};
    const long double weights[] = {1.L / 6, 2.L / 3, 1.L / 6};
    for (int i = 0; i < 3; ++i) {
        const long double x = 1 + std::sqrt(2.L) * nodes[i];
        const long double p = 1 - 2 * x + 3 * x * x;
        first += weights[i] * p;
        second += weights[i] * p * p;
    }
    EXPECT_LE(std::abs(result.first.value - first), 1e-14L);
    EXPECT_LE(std::abs(result.second.value - second), 1e-12L);
}

TEST(GaussianPolynomial, AffineCoordinateChangePreservesPolynomialDistribution)
{
    Eigen::Vector2d mean;
    mean << .5, -1;
    Eigen::Matrix2d covariance;
    covariance << 2, .25, .25, 1;
    Eigen::Vector2d v;
    v << 2, -.5;
    const long double c = .75L;
    const GaussianLaw original{mean, covariance};
    Eigen::Matrix2d rotation;
    rotation << .6, -.8, .8, .6;
    Eigen::Vector2d shift;
    shift << 1.25, -.25;
    const GaussianLaw transformed{rotation * mean + shift,
                                  rotation * covariance * rotation.transpose()};
    const Eigen::Vector2d newV = rotation * v;
    const auto a = evaluateGaussianPolynomial(original, affineCube(v, c));
    const auto b = evaluateGaussianPolynomial(
        transformed, affineCube(newV, c - newV.dot(shift)));
    EXPECT_LE(std::abs(a.first.value - b.first.value), 1e-11L);
    EXPECT_LE(std::abs(a.second.value - b.second.value), 1e-8L);
}

TEST(GaussianPolynomial, OptionalEventBoundUsesSecondMomentAndCallerProbability)
{
    GaussianLaw law{Eigen::VectorXd::Zero(1), Eigen::MatrixXd::Identity(1, 1)};
    const auto result = evaluateGaussianPolynomial(law, {{1, {2}}}, .25L);
    ASSERT_TRUE(result.weightedEventAbsoluteBound.has_value());
    EXPECT_GE(*result.weightedEventAbsoluteBound, std::sqrt(.75L));
    EXPECT_LE(*result.weightedEventAbsoluteBound - std::sqrt(.75L), 1e-14L);
    EXPECT_EQ(weightedEventBound(result, 0), 0);
    EXPECT_THROW(weightedEventBound(result, -.1L), std::invalid_argument);
    EXPECT_THROW(weightedEventBound(result, 1.1L), std::invalid_argument);
    EXPECT_THROW(weightedEventBound(
                     result, std::numeric_limits<long double>::infinity()),
                 std::invalid_argument);
}

TEST(GaussianPolynomial, EmptyAndCancellingPolynomialsPreserveZeroMoments)
{
    GaussianLaw law{Eigen::VectorXd::Constant(1, 2),
                    Eigen::MatrixXd::Identity(1, 1)};
    const auto empty = evaluateGaussianPolynomial(law, {});
    EXPECT_EQ(empty.first.value, 0);
    EXPECT_EQ(empty.second.value, 0);
    const auto cancelling =
        evaluateGaussianPolynomial(law, {{1, {3}}, {-1, {3}}});
    expectCovered(cancelling.first, 0);
    expectCovered(cancelling.second, 0);
}

TEST(GaussianPolynomial, RejectsInvalidCovariancesDimensionsAndCoefficients)
{
    GaussianLaw law{Eigen::VectorXd::Zero(2), Eigen::MatrixXd::Identity(2, 2)};
    const SparsePolynomial polynomial{{1, {1, 0}}};
    auto bad = law;
    bad.covariance.resize(1, 1);
    EXPECT_THROW(evaluateGaussianPolynomial(bad, polynomial),
                 std::invalid_argument);
    bad = law;
    bad.covariance(0, 1) = .1;
    EXPECT_THROW(evaluateGaussianPolynomial(bad, polynomial),
                 std::invalid_argument);
    bad = law;
    bad.covariance(0, 1) = bad.covariance(1, 0) = 2;
    EXPECT_THROW(evaluateGaussianPolynomial(bad, polynomial),
                 std::invalid_argument);
    bad = law;
    bad.covariance(0, 0) = -1e-20;
    EXPECT_THROW(evaluateGaussianPolynomial(bad, polynomial),
                 std::invalid_argument);
    bad = law;
    bad.mean[0] = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(evaluateGaussianPolynomial(bad, polynomial),
                 std::invalid_argument);
    EXPECT_THROW(evaluateGaussianPolynomial(law, {{1, {1}}}),
                 std::invalid_argument);
    EXPECT_THROW(
        evaluateGaussianPolynomial(
            law, {{std::numeric_limits<long double>::infinity(), {1, 0}}}),
        std::invalid_argument);
}

}  // namespace gpr::quantum::tests
