// SPDX-License-Identifier: MIT
#include <gtest/gtest.h>

#include <Eigen/Cholesky>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <Eigen/LU>
#include <Eigen/QR>
#include <cmath>

#include "gpr/quantum/GaussianTwistedRestriction.h"
#include "gpr/quantum/GaussianTwistedTrace.h"
#include "gpr/quantum/HarmonicReference.h"
#include "gpr/quantum/TwistedConstraintNewton.h"

namespace gpr::quantum {
namespace {
using M = Eigen::MatrixXd;
using V = Eigen::VectorXd;
M rotation(double angle)
{
    M p(2, 2);
    p << std::cos(angle), -std::sin(angle), std::sin(angle), std::cos(angle);
    return p;
}
PathPotential nonlinear()
{
    PathPotential p;
    p.evaluate = [](const V& x) {
        V g(2);
        g << 2 * x[0] + .4 * x[1] + .28 * std::pow(x[0], 3) + .13 * x[1] * x[1],
            .4 * x[0] + 3 * x[1] + .26 * x[0] * x[1];
        return PotentialEvaluation{
            x[0] * x[0] + .4 * x[0] * x[1] + 1.5 * x[1] * x[1] +
                .07 * std::pow(x[0], 4) + .13 * x[0] * x[1] * x[1],
            g};
    };
    p.hessian = [](const V& x) {
        M h(2, 2);
        h << 2 + .84 * x[0] * x[0], .4 + .26 * x[1], .4 + .26 * x[1],
            3 + .26 * x[0];
        return h;
    };
    return p;
}
M dense(const std::vector<gaussian::Segment>& links, const M& twist)
{
    const int d = twist.rows(), n = links.size(), total = d * n;
    M k = M::Zero(total, total);
    for (int j = 0; j < n; ++j) {
        M left = M::Zero(d, total), right = M::Zero(d, total);
        left.block(0, j * d, d, d) = M::Identity(d, d);
        if (j + 1 < n)
            right.block(0, (j + 1) * d, d, d) = M::Identity(d, d);
        else
            right.leftCols(d) = twist;
        k += left.transpose() * links[j].A * left +
             right.transpose() * links[j].rightEndpoint() * right -
             left.transpose() * links[j].L * right -
             right.transpose() * links[j].L.transpose() * left;
    }
    return k;
}
}  // namespace

TEST(HarmonicReference,
     ExactReactantTracePreservesStiffModesWithADifferentBarrierReference)
{
    M hs(2, 2);
    hs << -1, .3, .3, 2;
    const M r = rotation(.41);
    const M hr = r * (V(2) << 3, 16).finished().asDiagonal() * r.transpose();
    constexpr double duration = 2.3;
    const double expected =
        -std::log(2 * std::sinh(duration * std::sqrt(3.) / 2)) -
        std::log(2 * std::sinh(duration * 4 / 2));
    for (int n: {1, 2, 8, 32}) {
        const double h = duration / n;
        const auto exact = gaussian::traceDeterminant(
            std::vector<gaussian::Segment>(n, gaussian::exactSegment(hr, h)),
            M::Identity(2, 2));
        EXPECT_EQ(exact.dimension, 2 * n);
        EXPECT_NEAR(exact.logPositiveTrace(), expected, 2e-11);
        if (n == 8) {
            const HarmonicReference barrier(
                hs, h, ReferenceDiscretization::FrequencyFittedKinetic);
            const auto mesh = gaussian::traceDeterminant(
                std::vector<gaussian::Segment>(n, barrier.quadratic(hr, hr)),
                M::Identity(2, 2));
            EXPECT_GT(std::abs(mesh.logPositiveTrace() - expected), .01);
        }
    }
}

TEST(HarmonicReference,
     StationaryBathMatchesCoupledQuarticAndPreservesBothWells)
{
    M hs(2, 2);
    hs << 0, -8, -8, 16;
    M direction(2, 1);
    direction << 1, .5;
    M expected(2, 2);
    expected << 4, -8, -8, 16;
    const M bath = stationaryBathReference(hs, direction);
    EXPECT_LT((bath - expected).norm(), 2e-13);
    EXPECT_LT((bath * direction).norm(), 2e-13);
    PathPotential p;
    p.evaluate = [](const V& q) {
        const double x = q[0], z = q[1] - .5 * x;
        V g(2);
        g << 4 * x * (x * x - 1) - 8 * z, 16 * z;
        return PotentialEvaluation{(x * x - 1) * (x * x - 1) + 8 * z * z, g};
    };
    const MassMetric metric(V::Ones(2), V::Zero(2));
    PotentialPathOptions options;
    options.duration = 2.7;
    options.maximumIterations = 0;
    options.harmonicReferenceHessian = bath;
    Eigen::SelfAdjointEigenSolver<M> eigen(hs);
    const M positive = eigen.eigenvectors() *
                       eigen.eigenvalues().cwiseMax(0.).asDiagonal() *
                       eigen.eigenvectors().transpose();
    for (int n: {1, 2, 8, 24})
        for (double sign: {-1., 1.}) {
            const std::vector<V> path(n, V(sign * direction.col(0)));
            const AffinePathBoundary boundary{M::Identity(2, 2), V::Zero(2)};
            const auto result =
                optimizePotentialPath(path, metric, p, boundary, {}, options);
            EXPECT_LT(result.fullForce, 2e-12) << result.failure;
            EXPECT_NEAR(result.action, 0, 2e-13);
            auto positiveOptions = options;
            positiveOptions.harmonicReferenceHessian = positive;
            const auto shifted = optimizePotentialPath(
                path, metric, p, boundary, {}, positiveOptions);
            EXPECT_GT(shifted.fullForce, 1e-5);
        }
}

TEST(HarmonicReference, StationaryBathIsCovariantForSeveralReactionDirections)
{
    M a(2, 2);
    a << -2, .25, .25, -3;
    V b(2);
    b << .3, -.4;
    M h(3, 3);
    h.topLeftCorner(2, 2) = a;
    h.topRightCorner(2, 1) = b;
    h.bottomLeftCorner(1, 2) = b.transpose();
    h(2, 2) = 5;
    M directions = M::Identity(3, 2);
    const M expected =
        (M(3, 3) << 0, 0, 0, 0, 0, 0, 0, 0, 5 - b.dot(a.ldlt().solve(b)))
            .finished();
    const M r =
        Eigen::AngleAxisd(.37, V((V(3) << 1, 2, 3).finished().normalized()))
            .toRotationMatrix();
    M mixing(2, 2);
    mixing << 2, .4, -.3, 1;
    const M actual = stationaryBathReference(M(r * h * r.transpose()),
                                             M(r * directions * mixing));
    EXPECT_LT((actual - r * expected * r.transpose()).norm(), 1e-12);
    EXPECT_LT((actual * r * directions).norm(), 1e-12);
    EXPECT_NO_THROW(HarmonicReference(actual, .3));
    M bad = M::Identity(3, 1);
    EXPECT_THROW(stationaryBathReference(h, bad), std::invalid_argument);
    M dependent(3, 2);
    dependent.col(0) = directions.col(0);
    dependent.col(1) = dependent.col(0);
    EXPECT_THROW(stationaryBathReference(h, dependent), std::invalid_argument);
    EXPECT_THROW(stationaryBathReference(M(M::Identity(3, 3)), directions),
                 std::invalid_argument);
}

TEST(HarmonicReference, FreeLinkPreservesSmallDisplacementAtLargeOrigin)
{
    const HarmonicReference reference(M(M::Zero(1, 1)), .5);
    const V left = V::Constant(1, 1e8), right = V::Constant(1, 1e8 + .125);
    const PotentialEvaluation zero{0, V::Zero(1)};
    const auto link = reference.evaluate(left, right, zero, zero);
    EXPECT_DOUBLE_EQ(link.action, .015625);
    EXPECT_DOUBLE_EQ(link.leftGradient[0], -.25);
    EXPECT_DOUBLE_EQ(link.rightGradient[0], .25);
}

TEST(HarmonicReference, MatrixCouplingsMatchDenseKktWithNoncommutingTwist)
{
    M coupling(2, 2);
    coupling << .8, .2, .2, 1.1;
    const M twist = rotation(.53);
    ASSERT_GT((coupling * twist - twist * coupling).norm(), .1);
    for (int n: {1, 2, 7}) {
        const int total = 2 * n, k = 1;
        M normals(total, k);
        for (int j = 0; j < total; ++j)
            normals(j, 0) = std::sin(.3 + j * .4);
        normals /= normals.norm();
        std::vector<M> diag, blocks;
        std::vector<V> gradient;
        M full = M::Zero(total + k, total + k);
        V rhs(total + k), target = V::Constant(k, .07);
        for (int j = 0; j < n; ++j) {
            M diagonal = 4 * M::Identity(2, 2);
            diagonal(0, 0) += .1 * j;
            diag.push_back(diagonal);
            blocks.push_back(normals.middleRows(2 * j, 2));
            V g(2);
            g << std::cos(.2 + j), std::sin(.7 + j);
            gradient.push_back(g);
            rhs.segment(2 * j, 2) = -g;
            full.block(2 * j, 2 * j, 2, 2) += diagonal;
            M left = M::Zero(2, total), right = M::Zero(2, total);
            left.block(0, 2 * j, 2, 2).setIdentity();
            if (j + 1 < n)
                right.block(0, 2 * (j + 1), 2, 2).setIdentity();
            else
                right.leftCols(2) = twist;
            full.topLeftCorner(total, total) -=
                left.transpose() * coupling * right +
                right.transpose() * coupling * left;
        }
        full.topRightCorner(total, k) = normals;
        full.bottomLeftCorner(k, total) = normals.transpose();
        rhs.tail(k) = target;
        const V expected = full.fullPivLu().solve(rhs);
        const auto result = solveTwistedConstraints(diag, gradient, blocks,
                                                    coupling, twist, target);
        ASSERT_TRUE(result.invertible);
        for (int j = 0; j < n; ++j)
            EXPECT_LT(
                (result.displacement[j] - expected.segment(2 * j, 2)).norm(),
                3e-12);
        EXPECT_LT((result.multipliers - expected.tail(k)).norm(), 3e-12);
        EXPECT_LT(result.relativeResidual, 1e-12);
        EXPECT_LT(result.constraintResidual, 1e-12);
    }
}

TEST(HarmonicReference,
     OwnActionHessianAndMeasureMatchAffineMassCoordinateOracle)
{
    V mass(2), origin(2), offset(2);
    mass << 2, 5;
    origin << .1, -.3;
    offset << .2, -.1;
    MassMetric metric(mass, origin);
    const M twist = rotation(.4);
    const auto potential = nonlinear();
    PotentialPathOptions options;
    options.duration = 1.7;
    options.hbar = .8;
    options.maximumIterations = 0;
    options.retainQuadratic = true;
    options.harmonicReferenceHessian = M(2, 2);
    options.harmonicReferenceHessian << .4, .06, .06, .9;
    for (int n: {1, 2, 5}) {
        std::vector<V> path;
        for (int j = 0; j < n; ++j) {
            V q(2);
            q << .2 + .03 * j, -.1 + .02 * j;
            path.push_back(q);
        }
        const AffinePathBoundary boundary{twist, offset};
        const auto evaluated = optimizePotentialPath(path, metric, potential,
                                                     boundary, {}, options);
        ASSERT_EQ(evaluated.fluctuationSegments.size(), std::size_t(n))
            << evaluated.failure;
        EXPECT_EQ(evaluated.hessianEvaluations, std::size_t(n + 1));
        const M k = dense(evaluated.fluctuationSegments, twist);
        const double h = options.duration / n, eps = 2e-6;
        auto pointOptions = options;
        pointOptions.retainQuadratic = false;
        for (int col = 0; col < 2 * n; ++col) {
            auto plus = path, minus = path;
            plus[col / 2][col % 2] += eps;
            minus[col / 2][col % 2] -= eps;
            const auto a = optimizePotentialPath(plus, metric, potential,
                                                 boundary, {}, pointOptions);
            const auto b = optimizePotentialPath(minus, metric, potential,
                                                 boundary, {}, pointOptions);
            EXPECT_NEAR((a.action - b.action) / (2 * eps),
                        h * evaluated.fullGradient[col / 2][col % 2], 2e-8);
            V column(2 * n);
            for (int j = 0; j < n; ++j)
                column.segment(2 * j, 2) =
                    h * (a.fullGradient[j] - b.fullGradient[j]) / (2 * eps);
            EXPECT_LT((column - k.col(col)).norm(), 2e-7);
        }
        Eigen::SelfAdjointEigenSolver<M> eigen(k);
        ASSERT_GT(eigen.eigenvalues().minCoeff(), 0);
        double linkLog = 0;
        for (const auto& link: evaluated.fluctuationSegments)
            linkLog += link.logDetL;
        const auto trace =
            gaussian::traceDeterminant(evaluated.fluctuationSegments, twist);
        EXPECT_NEAR(*trace.logAbsNormalizedDet,
                    eigen.eigenvalues().array().log().sum() - linkLog, 2e-11);
        M normal = M::Zero(2 * n, 1);
        normal(0, 0) = 1;
        const auto covariance = gaussian::restrictedTraceCovarianceProjection(
            evaluated.fluctuationSegments, twist, normal,
            M(M::Identity(2 * n, 2 * n)), options.hbar);
        M expected = M::Zero(2 * n, 2 * n);
        expected.bottomRightCorner(2 * n - 1, 2 * n - 1) =
            options.hbar * k.bottomRightCorner(2 * n - 1, 2 * n - 1).inverse();
        EXPECT_LT((covariance.covariance - expected).norm(), 2e-10);
    }
}

TEST(HarmonicReference,
     StiffHarmonicTraceIsExactAcrossMeshesAndOptimizerUsesSameAction)
{
    V frequencies(2);
    frequencies << 1.3, 17;
    const M r = rotation(.31),
            hessian = r * frequencies.array().square().matrix().asDiagonal() *
                      r.transpose();
    PathPotential p;
    p.evaluate = [hessian](const V& x) {
        return PotentialEvaluation{.5 * x.dot(hessian * x), V(hessian * x)};
    };
    p.hessian = [hessian](const V&) { return hessian; };
    MassMetric metric(V::Ones(2), V::Zero(2));
    PotentialPathOptions options;
    options.duration = 3.2;
    options.forceTolerance = 1e-9;
    options.harmonicReferenceHessian = hessian;
    options.retainQuadratic = true;
    options.maximumStep = 1;
    double expected = 0;
    for (double w: frequencies)
        expected -= std::log(2 * std::sinh(.5 * options.duration * w));
    for (int n: {1, 2, 8, 32}) {
        const auto result = optimizePotentialPath(
            std::vector<V>(n, V::Constant(2, .2)), metric, p,
            {M(M::Identity(2, 2)), V::Zero(2)}, {}, options);
        ASSERT_TRUE(result.converged) << result.failure;
        EXPECT_LT(result.fullForce, options.forceTolerance);
        EXPECT_NEAR(result.action, 0, 1e-18);
        const auto trace = gaussian::traceDeterminant(
            result.fluctuationSegments, M(M::Identity(2, 2)));
        EXPECT_NEAR(trace.logPositiveTrace(), expected, 2e-10);
    }
    M invalid = hessian;
    invalid(0, 0) = -100;
    EXPECT_THROW(HarmonicReference(invalid, .2), std::invalid_argument);
}
}  // namespace gpr::quantum
