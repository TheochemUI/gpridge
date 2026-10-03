// SPDX-License-Identifier: MIT
// Copyright (c) 2026 Theochem @ Haskoli Islands
//
// UA-NEB / UA-Dimer (Yu and Wang, DOI 10.48550/arxiv.2605.24401).
// The properties that make the anisotropic projection safe to substitute for
// the Euclidean one: it is a projector, it annihilates the tangent, it reduces
// to the classical form at Sigma = I, and it leaves stationary points of the
// mean potential stationary.

#include <gtest/gtest.h>

#include <Eigen/Eigenvalues>
#include <cmath>
#include <random>

#include "gpr/ml/UncertaintyAwareSaddle.h"

namespace {

/// A symmetric positive definite covariance with a prescribed condition
/// number, so anisotropy is a controlled quantity rather than an accident.
Eigen::MatrixXd anisotropicCovariance(Eigen::Index n, double condition,
                                      unsigned seed)
{
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    Eigen::MatrixXd A(n, n);
    for (Eigen::Index i = 0; i < n; ++i)
        for (Eigen::Index j = 0; j < n; ++j)
            A(i, j) = g(rng);
    const Eigen::HouseholderQR<Eigen::MatrixXd> qr(A);
    const Eigen::MatrixXd Q = qr.householderQ();
    Eigen::VectorXd d(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        d(i) = std::pow(condition,
                        -static_cast<double>(i) / static_cast<double>(n - 1));
    }
    return Q * d.asDiagonal() * Q.transpose();
}

Eigen::VectorXd randomVector(Eigen::Index n, unsigned seed)
{
    std::mt19937_64 rng(seed);
    std::normal_distribution<double> g(0.0, 1.0);
    Eigen::VectorXd v(n);
    for (Eigen::Index i = 0; i < n; ++i)
        v(i) = g(rng);
    return v;
}

}  // namespace

TEST(UncertaintyAwareSaddle, ReducesToTheClassicalProjectionWhenIsotropic)
{
    // Sigma = I must give back F - (F . tau_hat) tau_hat exactly, so the
    // classical method is recovered rather than approximated.
    const Eigen::Index n = 9;
    const Eigen::VectorXd tau = randomVector(n, 1);
    const Eigen::VectorXd f = randomVector(n, 2);
    const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(n, n);

    const Eigen::VectorXd ua = gpr::uasaddle::projectPerpendicular(f, tau, I);
    const Eigen::VectorXd classical =
        gpr::uasaddle::projectPerpendicularIsotropic(f, tau);
    EXPECT_LT((ua - classical).norm() / classical.norm(), 1e-14);

    // And a scaled identity is the same projection: only the metric's shape
    // matters, not its magnitude.
    const Eigen::VectorXd scaled =
        gpr::uasaddle::projectPerpendicular(f, tau, 17.3 * I);
    EXPECT_LT((scaled - classical).norm() / classical.norm(), 1e-14);
}

TEST(UncertaintyAwareSaddle, AnnihilatesTheTangentAndIsIdempotent)
{
    const Eigen::Index n = 8;
    const Eigen::MatrixXd cov = anisotropicCovariance(n, 1e4, 7);
    const Eigen::VectorXd tau = randomVector(n, 3);
    const Eigen::MatrixXd P = gpr::uasaddle::obliqueNormalProjector(tau, cov);

    EXPECT_LT((P * tau).norm() / tau.norm(), 1e-12);
    EXPECT_LT((P * P - P).norm() / P.norm(), 1e-12);
    // An oblique projector is not symmetric; if it were, it would be the
    // Euclidean one and the anisotropy would have been discarded.
    EXPECT_GT((P - P.transpose()).norm() / P.norm(), 1e-6);
}

TEST(UncertaintyAwareSaddle, ResultIsOrthogonalToTheTangentInTheInverseMetric)
{
    // The defining property: the projected force carries no tangent component
    // as measured by Sigma^{-1}, which is the sense in which it is "normal".
    const Eigen::Index n = 10;
    const Eigen::MatrixXd cov = anisotropicCovariance(n, 1e5, 11);
    const Eigen::VectorXd tau = randomVector(n, 4);
    const Eigen::VectorXd f = randomVector(n, 5);

    const Eigen::VectorXd perp =
        gpr::uasaddle::projectPerpendicular(f, tau, cov);
    const Eigen::VectorXd w = cov.llt().solve(tau);
    EXPECT_LT(std::fabs(w.dot(perp)) / (w.norm() * perp.norm()), 1e-12);

    // Under anisotropy it is NOT Euclidean-orthogonal; that is the whole point.
    EXPECT_GT(std::fabs(tau.dot(perp)) / (tau.norm() * perp.norm()), 1e-6);
}

TEST(UncertaintyAwareSaddle, StationaryPointsOfTheMeanPotentialSurvive)
{
    // Geometry preservation: a vanishing mean force stays vanishing whatever
    // the covariance claims, so the projection cannot move a saddle.
    const Eigen::Index n = 7;
    const Eigen::VectorXd zero = Eigen::VectorXd::Zero(n);
    const Eigen::VectorXd tau = randomVector(n, 6);
    for (double cond: {1.0, 1e3, 1e6}) {
        const Eigen::MatrixXd cov = anisotropicCovariance(n, cond, 13);
        const Eigen::VectorXd perp =
            gpr::uasaddle::projectPerpendicular(zero, tau, cov);
        EXPECT_LT(perp.norm(), 1e-14) << "condition " << cond;
    }
}

TEST(UncertaintyAwareSaddle, ForceAlongTheTangentIsRemovedEntirely)
{
    const Eigen::Index n = 6;
    const Eigen::MatrixXd cov = anisotropicCovariance(n, 1e3, 17);
    const Eigen::VectorXd tau = randomVector(n, 8);
    const Eigen::VectorXd along = 2.5 * tau;
    const Eigen::VectorXd perp =
        gpr::uasaddle::projectPerpendicular(along, tau, cov);
    EXPECT_LT(perp.norm() / along.norm(), 1e-12);
}

TEST(UncertaintyAwareSaddle, TangentScaleDoesNotChangeTheProjection)
{
    const Eigen::Index n = 6;
    const Eigen::MatrixXd cov = anisotropicCovariance(n, 1e4, 19);
    const Eigen::VectorXd tau = randomVector(n, 9);
    const Eigen::VectorXd f = randomVector(n, 10);
    const Eigen::VectorXd a = gpr::uasaddle::projectPerpendicular(f, tau, cov);
    const Eigen::VectorXd b =
        gpr::uasaddle::projectPerpendicular(f, -3.75 * tau, cov);
    EXPECT_LT((a - b).norm() / a.norm(), 1e-12);
}

TEST(UncertaintyAwareSaddle, DimerRotationMatchesTheClassicalFormWhenIsotropic)
{
    const Eigen::Index n = 9;
    const Eigen::VectorXd f1 = randomVector(n, 21);
    const Eigen::VectorXd f2 = randomVector(n, 22);
    const Eigen::VectorXd axis = randomVector(n, 23);
    const Eigen::MatrixXd I = Eigen::MatrixXd::Identity(n, n);

    const Eigen::VectorXd ua =
        gpr::uasaddle::covarianceWeightedRotationForce(f1, f2, axis, I);
    const Eigen::VectorXd d = f1 - f2;
    const Eigen::VectorXd classical =
        -2.0 * gpr::uasaddle::projectPerpendicularIsotropic(d, axis);
    EXPECT_LT((ua - classical).norm() / classical.norm(), 1e-14);
}

TEST(UncertaintyAwareSaddle, DimerRotationCarriesNoAxialComponent)
{
    // A rotation that moved along its own axis would change the dimer
    // separation rather than its orientation.
    const Eigen::Index n = 8;
    const Eigen::MatrixXd cov = anisotropicCovariance(n, 1e4, 29);
    const Eigen::VectorXd f1 = randomVector(n, 24);
    const Eigen::VectorXd f2 = randomVector(n, 25);
    const Eigen::VectorXd axis = randomVector(n, 26);
    const Eigen::VectorXd theta =
        gpr::uasaddle::covarianceWeightedRotationForce(f1, f2, axis, cov);
    const Eigen::VectorXd w = cov.llt().solve(axis);
    EXPECT_LT(std::fabs(w.dot(theta)) / (w.norm() * theta.norm()), 1e-12);
}

TEST(UncertaintyAwareSaddle, DirectionalUncertaintyTracksTheSpectrum)
{
    // Along an eigenvector the reported uncertainty is the square root of that
    // eigenvalue, so the number means what it claims to.
    const Eigen::Index n = 6;
    const Eigen::MatrixXd cov = anisotropicCovariance(n, 1e4, 31);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(cov);
    ASSERT_EQ(es.info(), Eigen::Success);
    for (Eigen::Index k = 0; k < n; ++k) {
        const double got = gpr::uasaddle::directionalUncertainty(
            es.eigenvectors().col(k), cov);
        EXPECT_NEAR(got, std::sqrt(es.eigenvalues()(k)), 1e-10) << "mode " << k;
    }
}

TEST(UncertaintyAwareSaddle, RejectsIndefiniteCovarianceAndBadShapes)
{
    const Eigen::Index n = 5;
    const Eigen::VectorXd tau = randomVector(n, 33);
    const Eigen::VectorXd f = randomVector(n, 34);

    // A covariance with a negative eigenvalue is not a covariance; refusing is
    // better than projecting along a direction of imaginary uncertainty.
    Eigen::MatrixXd bad = Eigen::MatrixXd::Identity(n, n);
    bad(2, 2) = -1.0;
    EXPECT_THROW(gpr::uasaddle::projectPerpendicular(f, tau, bad),
                 std::invalid_argument);

    const Eigen::MatrixXd wrong = Eigen::MatrixXd::Identity(n + 1, n + 1);
    EXPECT_THROW(gpr::uasaddle::projectPerpendicular(f, tau, wrong),
                 std::invalid_argument);

    Eigen::VectorXd nan_force = f;
    nan_force(0) = std::numeric_limits<double>::quiet_NaN();
    EXPECT_THROW(gpr::uasaddle::projectPerpendicular(
                     nan_force, tau, Eigen::MatrixXd::Identity(n, n)),
                 std::invalid_argument);
}

TEST(UncertaintyAwareSaddle, ExtremeVarianceRatiosStayFinite)
{
    // The band probe produced variances spanning about fifteen orders of
    // magnitude, and the weights are tau/sigma^2, so the arithmetic has to
    // survive ratios far past that without emitting a NaN force.
    const Eigen::Index n = 6;
    Eigen::VectorXd tau(n), f(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        tau(i) = 0.3 + 0.1 * static_cast<double>(i);
        f(i) = 1.0 - 0.2 * static_cast<double>(i);
    }
    for (double tiny: {1e-23, 1e-120, 1e-300, 0.0}) {
        Eigen::VectorXd variance = Eigen::VectorXd::Constant(n, 1.0);
        variance(2) = tiny;
        const Eigen::VectorXd out =
            gpr::uasaddle::projectPerpendicularDiagonal(f, tau, variance);
        ASSERT_EQ(out.size(), n) << "tiny = " << tiny;
        EXPECT_TRUE(out.allFinite()) << "tiny = " << tiny;
    }
}

TEST(UncertaintyAwareSaddle, DiagonalMatchesTheDenseFormOnTheSameMetric)
{
    // The diagonal fast path and the general dense projection must agree when
    // handed the same covariance; otherwise the cheap path is a different
    // method wearing the same name.
    const Eigen::Index n = 7;
    Eigen::VectorXd tau(n), f(n), variance(n);
    for (Eigen::Index i = 0; i < n; ++i) {
        tau(i) = std::sin(0.9 * static_cast<double>(i + 1));
        f(i) = std::cos(0.4 * static_cast<double>(i + 1));
        variance(i) = 0.05 + 0.5 * static_cast<double>(i);
    }
    const Eigen::MatrixXd dense = variance.asDiagonal();
    const Eigen::VectorXd a =
        gpr::uasaddle::projectPerpendicularDiagonal(f, tau, variance);
    const Eigen::VectorXd b =
        gpr::uasaddle::projectPerpendicular(f, tau, dense);
    EXPECT_LT((a - b).norm() / b.norm(), 1e-12);
}
