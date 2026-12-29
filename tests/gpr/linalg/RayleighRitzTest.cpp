#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <limits>

#include "gpr/linalg/RayleighRitz.h"

namespace {

Eigen::MatrixXd rotatedDiagonalMatrix()
{
    Eigen::MatrixXd Q(4, 4);
    Q << 0.5, 0.5, 0.5, 0.5, -0.5, 0.5, -0.5, 0.5, 0.5, -0.5, -0.5, 0.5, -0.5,
        -0.5, 0.5, 0.5;
    const Eigen::Vector4d lambda(-3.0, -0.25, 1.5, 4.0);
    return Q * lambda.asDiagonal() * Q.transpose();
}

}  // namespace

TEST(RayleighRitzTest, JacobiDavidsonCorrectionSolvesKktSystem)
{
    const Eigen::MatrixXd A = rotatedDiagonalMatrix();
    Eigen::VectorXd u(4);
    u << 0.25, -0.5, 0.75, -0.35;
    u.normalize();
    const double theta = u.dot(A * u);
    const Eigen::VectorXd r = A * u - theta * u;

    double alpha = 0.0;
    Eigen::VectorXd t;
    ASSERT_TRUE(
        gpr::linalg::jacobiDavidsonCorrection(A, theta, r, u, t, &alpha));

    const Eigen::VectorXd stationarity =
        (A - theta * Eigen::MatrixXd::Identity(4, 4)) * t + alpha * u + r;
    EXPECT_NEAR(u.dot(t), 0.0, 1.0e-12);
    EXPECT_NEAR(stationarity.norm(), 0.0, 1.0e-10);
    EXPECT_TRUE(t.allFinite());
}

TEST(RayleighRitzTest, JacobiDavidsonCorrectionLeavesTheMeasuredSpan)
{
    const Eigen::MatrixXd A = rotatedDiagonalMatrix();
    Eigen::MatrixXd measured(4, 2);
    measured << 1.0, 0.2, 0.5, 1.0, -0.3, 0.7, 0.1, -0.4;
    const Eigen::MatrixXd basis =
        Eigen::HouseholderQR<Eigen::MatrixXd>(measured).householderQ() *
        Eigen::MatrixXd::Identity(4, 2);
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> ritz(
        basis.transpose() * A * basis);
    const double theta = ritz.eigenvalues()(0);
    const Eigen::VectorXd mode = basis * ritz.eigenvectors().col(0);
    const Eigen::VectorXd r = A * mode - theta * mode;

    Eigen::Vector2d alpha;
    Eigen::VectorXd t;
    ASSERT_TRUE(gpr::linalg::jacobiDavidsonCorrection(A, theta, r, basis, t,
                                                      alpha.data()));
    EXPECT_GT(t.norm(), 1.0e-3);
    EXPECT_NEAR((basis.transpose() * t).norm(), 0.0, 1.0e-12);
    const Eigen::VectorXd stationarity =
        (A - theta * Eigen::MatrixXd::Identity(4, 4)) * t + basis * alpha + r;
    EXPECT_NEAR(stationarity.norm(), 0.0, 1.0e-10);

    // The length of a constraint column does not matter.
    const Eigen::MatrixXd scaled =
        basis * Eigen::Vector2d(2.0, 0.5).asDiagonal();
    Eigen::VectorXd same;
    ASSERT_TRUE(
        gpr::linalg::jacobiDavidsonCorrection(A, theta, r, scaled, same));
    EXPECT_NEAR((same - t).norm(), 0.0, 1.0e-10);
}

TEST(RayleighRitzTest, OrthonormalComplementSpansTheRest)
{
    Eigen::MatrixXd span(5, 2);
    span << 1.0, 0.2, 0.5, 1.0, -0.3, 0.7, 0.1, -0.4, 2.0, 0.0;
    const Eigen::MatrixXd rest = gpr::linalg::orthonormalComplement(span);
    ASSERT_EQ(rest.rows(), 5);
    ASSERT_EQ(rest.cols(), 3);
    EXPECT_NEAR(
        (rest.transpose() * rest - Eigen::MatrixXd::Identity(3, 3)).norm(), 0.0,
        1.0e-14);
    EXPECT_NEAR((span.transpose() * rest).norm(), 0.0, 1.0e-14);

    const Eigen::MatrixXd whole =
        gpr::linalg::orthonormalComplement(Eigen::MatrixXd(3, 0));
    EXPECT_EQ(whole, Eigen::MatrixXd::Identity(3, 3));
    const Eigen::MatrixXd nothing =
        gpr::linalg::orthonormalComplement(Eigen::MatrixXd::Identity(3, 3));
    EXPECT_EQ(nothing.rows(), 3);
    EXPECT_EQ(nothing.cols(), 0);
    const Eigen::MatrixXd empty =
        gpr::linalg::orthonormalComplement(Eigen::MatrixXd(0, 0));
    EXPECT_EQ(empty.rows(), 0);
    EXPECT_EQ(empty.cols(), 0);
}

TEST(RayleighRitzTest, MatrixFreeSolveMatchesDenseLowestEigenpair)
{
    const Eigen::MatrixXd A = rotatedDiagonalMatrix();
    Eigen::VectorXd seed(4);
    seed << 1.0, -0.25, 0.5, 0.1;
    seed.normalize();

    gpr::linalg::RayleighRitzOptions opts;
    opts.max_subspace = A.rows();
    opts.relative_residual_tolerance =
        std::sqrt(std::numeric_limits<double>::epsilon());
    opts.eigenvector_angle_tolerance = 0.0;
    opts.allow_full_subspace_fallback = true;

    std::size_t matvecs = 0;
    const auto result = gpr::linalg::lowestEigenpairRayleighRitz(
        A.rows(),
        [&](const Eigen::VectorXd& x, Eigen::VectorXd& y) {
            y = A * x;
            ++matvecs;
            return true;
        },
        seed, opts);

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(A);
    ASSERT_TRUE(result.converged);
    ASSERT_EQ(result.eigenvector.size(), A.rows());
    EXPECT_NEAR(result.eigenvalue, es.eigenvalues()(0), 1.0e-10);
    EXPECT_NEAR(std::abs(result.eigenvector.dot(es.eigenvectors().col(0))), 1.0,
                1.0e-10);
    EXPECT_EQ(result.matvecs, matvecs);
}

TEST(RayleighRitzTest, GapCertificateAcceptsAngleBound)
{
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(3, 3);
    A.diagonal() << -2.0, 1.0, 6.0;

    Eigen::VectorXd seed(3);
    seed << 1.0, 1.0e-3, 0.0;
    seed.normalize();

    gpr::linalg::RayleighRitzOptions opts;
    opts.max_subspace = 1;
    opts.relative_residual_tolerance = 0.0;
    opts.eigenvector_angle_tolerance = std::sin(2.0e-3);
    opts.separation_lower_bound = 3.0;
    opts.allow_full_subspace_fallback = false;

    const auto result = gpr::linalg::lowestEigenpairRayleighRitz(
        A.rows(),
        [&](const Eigen::VectorXd& x, Eigen::VectorXd& y) {
            y = A * x;
            return true;
        },
        seed, opts);

    ASSERT_TRUE(result.converged);
    EXPECT_EQ(result.basis_size, 1);
    EXPECT_NEAR(std::abs(result.eigenvector(0)), 1.0, 2.0e-6);
    EXPECT_LE(result.residual_norm,
              opts.eigenvector_angle_tolerance * opts.separation_lower_bound);
}

TEST(RayleighRitzTest, EigenvalueRelativeResidualAcceptsRotationBound)
{
    Eigen::MatrixXd A = Eigen::MatrixXd::Zero(3, 3);
    A.diagonal() << -2.0, 1.0, 6.0;

    Eigen::VectorXd seed(3);
    seed << 1.0, 0.1, 0.0;
    seed.normalize();

    constexpr double angle_tolerance = 0.2;
    gpr::linalg::RayleighRitzOptions opts;
    opts.max_subspace = 1;
    opts.relative_residual_tolerance = 0.0;
    opts.eigenvector_angle_tolerance = 0.0;
    opts.eigenvalue_relative_residual_tolerance =
        std::tan(2.0 * angle_tolerance);
    opts.allow_full_subspace_fallback = false;

    const auto result = gpr::linalg::lowestEigenpairRayleighRitz(
        A.rows(),
        [&](const Eigen::VectorXd& x, Eigen::VectorXd& y) {
            y = A * x;
            return true;
        },
        seed, opts);

    ASSERT_TRUE(result.converged);
    ASSERT_LT(result.eigenvalue, 0.0);
    EXPECT_LE(
        0.5 * std::atan(result.residual_norm / std::abs(result.eigenvalue)),
        angle_tolerance);
}
