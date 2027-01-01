// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <array>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include "gpr/bo/ComposableKernel.h"
#include "gpr/bo/MultiOutputPodGp.h"
#include "gpr/bo/ScalarGaussianProcess.h"
#include "gpr/bo/SpectralApproximations.h"
#include "gpr/bo/StationaryKernel.h"
#include "gpr/linalg/LegendreRule.h"

namespace {

Eigen::MatrixXd kron2(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B)
{
    Eigen::MatrixXd out(A.rows() * B.rows(), A.cols() * B.cols());
    for (Eigen::Index i = 0; i < A.rows(); ++i) {
        for (Eigen::Index j = 0; j < A.cols(); ++j) {
            out.block(i * B.rows(), j * B.cols(), B.rows(), B.cols()) =
                A(i, j) * B;
        }
    }
    return out;
}

Eigen::MatrixXd denseSpdePrecision(
    const std::vector<gpr::bo::AxisOperators1D>& axes, double kappa, int alpha,
    double tau)
{
    const std::size_t d = axes.size();
    Eigen::MatrixXd M, K;
    if (d == 1) {
        M = axes[0].mass;
        K = axes[0].stiffness;
    } else if (d == 2) {
        // Layout i0 + n0 * i1 corresponds to kron(axis1, axis0).
        M = kron2(axes[1].mass, axes[0].mass);
        K = kron2(axes[1].mass, axes[0].stiffness) +
            kron2(axes[1].stiffness, axes[0].mass);
    } else {
        M = kron2(axes[2].mass, kron2(axes[1].mass, axes[0].mass));
        K = kron2(axes[2].mass, kron2(axes[1].mass, axes[0].stiffness)) +
            kron2(axes[2].mass, kron2(axes[1].stiffness, axes[0].mass)) +
            kron2(axes[2].stiffness, kron2(axes[1].mass, axes[0].mass));
    }
    const Eigen::MatrixXd A = kappa * kappa * M + K;
    const Eigen::MatrixXd MinvA = M.ldlt().solve(A);
    Eigen::MatrixXd P = Eigen::MatrixXd::Identity(M.rows(), M.cols());
    for (int p = 0; p < alpha; ++p)
        P = P * MinvA;
    Eigen::MatrixXd Q = (tau * tau) * (M * P);
    return 0.5 * (Q + Q.transpose());
}

}  // namespace

TEST(LegendreRules, IntegrateMonomialsAndPreserveTheBoundaryTerm)
{
    using gpr::quadrature::gaussLegendre;
    using gpr::quadrature::lobatto;
    EXPECT_THROW(gaussLegendre(0), std::invalid_argument);
    EXPECT_THROW(lobatto(0), std::invalid_argument);
    EXPECT_THROW(lobatto(std::numeric_limits<int>::max()),
                 std::invalid_argument);
    for (int order: {1, 2, 5, 12, 32}) {
        SCOPED_TRACE(order);
        const auto gauss = gaussLegendre(order);
        const auto collocation = lobatto(order);
        ASSERT_EQ(gauss.nodes.size(), order);
        ASSERT_EQ(collocation.nodes.size(), order + 1);
        const auto check = [order](const auto& rule) {
            Eigen::VectorXd powers = Eigen::VectorXd::Ones(rule.nodes.size());
            for (int k = 0; k < 2 * order; ++k) {
                SCOPED_TRACE(k);
                const double exact = k % 2 ? 0.0 : 2.0 / (k + 1);
                EXPECT_NEAR(rule.weights.dot(powers), exact, 1e-13);
                powers.array() *= rule.nodes.array();
            }
        };
        check(gauss);
        check(collocation);
        const Eigen::MatrixXd wd =
            collocation.weights.asDiagonal() * collocation.derivative;
        Eigen::MatrixXd boundary = Eigen::MatrixXd::Zero(order + 1, order + 1);
        boundary(0, 0) = -1.0;
        boundary(order, order) = 1.0;
        EXPECT_LT((wd + wd.transpose() - boundary).cwiseAbs().maxCoeff(),
                  1e-13);
    }
}

TEST(ContinuumRadials, RationalQuadraticDerivativesAndSELimit)
{
    const gpr::bo::RationalQuadratic rq(2.5, 1.5);
    const double eps = 1e-6;
    for (double q: {0.05, 0.5, 2.0, 5.0}) {
        const double fd1 = (rq(q + eps) - rq(q - eps)) / (2.0 * eps);
        const double fd2 =
            (rq.derivative(q + eps) - rq.derivative(q - eps)) / (2.0 * eps);
        EXPECT_NEAR(rq.derivative(q), fd1, 1e-7);
        EXPECT_NEAR(rq.secondDerivative(q), fd2, 1e-7);
    }
    const gpr::bo::RationalQuadratic rq_large(1.7, 1e7);
    const gpr::bo::SquaredExponential se(1.7);
    EXPECT_NEAR(rq_large(1.3), se(1.3), 1e-6);
    EXPECT_NEAR(rq_large.derivative(1.3), se.derivative(1.3), 1e-6);
    EXPECT_NEAR(rq_large.secondDerivative(1.3), se.secondDerivative(1.3), 1e-6);
}

TEST(ContinuumRadials, WendlandCompactSupportAndDerivatives)
{
    const gpr::bo::WendlandC2 w2(1.8);
    const gpr::bo::WendlandC4 w4(1.8);
    EXPECT_DOUBLE_EQ(w2(1.0), 0.0);
    EXPECT_DOUBLE_EQ(w2(2.5), 0.0);
    EXPECT_DOUBLE_EQ(w4(1.0), 0.0);
    EXPECT_DOUBLE_EQ(w4(2.5), 0.0);
    EXPECT_DOUBLE_EQ(w2(0.0), 1.8);
    EXPECT_DOUBLE_EQ(w4(0.0), 1.8);

    const double eps = 1e-6;
    for (double q: {0.04, 0.25, 0.64}) {
        EXPECT_NEAR(w2.derivative(q), (w2(q + eps) - w2(q - eps)) / (2.0 * eps),
                    1e-6);
        EXPECT_NEAR(
            w2.secondDerivative(q),
            (w2.derivative(q + eps) - w2.derivative(q - eps)) / (2.0 * eps),
            1e-5);
        EXPECT_NEAR(w4.derivative(q), (w4(q + eps) - w4(q - eps)) / (2.0 * eps),
                    1e-6);
        EXPECT_NEAR(
            w4.secondDerivative(q),
            (w4.derivative(q + eps) - w4.derivative(q - eps)) / (2.0 * eps),
            1e-5);
    }
    EXPECT_TRUE(std::isfinite(w4.secondDerivative(0.0)));
    EXPECT_NEAR(w4.secondDerivative(0.0), 140.0 * 1.8, 1e-12);
}

TEST(ComposableKernel, LinearPlusMatern52AndPoly2PlusSEExtrapolateExactly)
{
    Eigen::MatrixXd X(10, 2);
    Eigen::VectorXd y_lin(10);
    Eigen::VectorXd y_quad(10);
    for (int i = 0; i < 10; ++i) {
        const double x0 = -1.0 + 0.2 * i;
        const double x1 = 0.5 - 0.1 * i + 0.05 * (i % 3);
        X(i, 0) = x0;
        X(i, 1) = x1;
        y_lin[i] = 1.5 + 2.3 * x0 - 0.7 * x1;
        y_quad[i] = 0.5 - 1.2 * x0 + 0.8 * x1 + 0.6 * x0 * x0 - 0.4 * x0 * x1 +
                    0.9 * x1 * x1;
    }

    const auto k_lin = gpr::bo::sumKernel(
        gpr::bo::PolynomialKernel(1, 100.0, 1.0, 1.0),
        gpr::bo::stationaryKernel(
            gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 2.0)),
            gpr::bo::Matern52(1e-4)));
    gpr::bo::ScalarGaussianProcess gp_lin(k_lin);
    ASSERT_TRUE(gp_lin.fit(X, y_lin, 1e-12));

    Eigen::VectorXd q(2);
    q << 1.8, -0.9;
    double mean = 0.0, sd = 0.0;
    gp_lin.predict(q, mean, sd);
    EXPECT_NEAR(mean, 1.5 + 2.3 * 1.8 - 0.7 * (-0.9), 1e-5);

    const auto k_quad = gpr::bo::sumKernel(
        gpr::bo::PolynomialKernel(2, 100.0, 1.0, 1.0),
        gpr::bo::stationaryKernel(
            gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 2.0)),
            gpr::bo::SquaredExponential(1e-5)));
    gpr::bo::ScalarGaussianProcess gp_quad(k_quad);
    ASSERT_TRUE(gp_quad.fit(X, y_quad, 1e-12));
    gp_quad.predict(q, mean, sd);
    const double exact_q = 0.5 - 1.2 * 1.8 + 0.8 * (-0.9) + 0.6 * 1.8 * 1.8 -
                           0.4 * 1.8 * (-0.9) + 0.9 * 0.9 * 0.9;
    EXPECT_NEAR(mean, exact_q, 1e-4);
}

TEST(ComposableKernel, PeriodicAndSpectralMixtureArePositiveDefinite)
{
    Eigen::MatrixXd X(16, 2);
    for (int i = 0; i < 16; ++i) {
        X(i, 0) = 0.25 * i;
        X(i, 1) = std::sin(0.4 * i);
    }

    const gpr::bo::PeriodicKernel per(1.5, 2.0, 0.8);
    std::vector<gpr::bo::SpectralMixtureComponent> comps(2);
    comps[0].weight = 0.7;
    comps[0].mean = Eigen::VectorXd::Constant(2, 0.25);
    comps[0].variance = Eigen::VectorXd::Constant(2, 0.1);
    comps[1].weight = 0.3;
    comps[1].mean = Eigen::VectorXd::Constant(2, 0.9);
    comps[1].variance = Eigen::VectorXd::Constant(2, 0.2);
    const gpr::bo::SpectralMixtureKernel sm(comps);

    const auto combined = gpr::bo::sumKernel(gpr::bo::productKernel(per, sm),
                                             gpr::bo::ConstantKernel(0.1));

    Eigen::MatrixXd K(16, 16);
    for (int i = 0; i < 16; ++i) {
        for (int j = 0; j < 16; ++j) {
            K(i, j) = combined.covariance(X.row(i), X.row(j));
        }
    }
    EXPECT_LT((K - K.transpose()).norm(), 1e-14);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(K);
    EXPECT_GT(es.eigenvalues().minCoeff(), -1e-12);
}

TEST(HelmholtzVectorKernel, DivergenceFreeCurlFreeAndPositiveDefinite)
{
    const double eps = 1e-6;
    for (int dim: {2, 3}) {
        const auto k_df =
            gpr::bo::HelmholtzVectorKernel::divergenceFree(dim, 1.3, 0.9);
        const auto k_cf =
            gpr::bo::HelmholtzVectorKernel::curlFree(dim, 0.8, 1.1);
        const gpr::bo::HelmholtzVectorKernel k_lame(dim, 0.8, 1.1, 1.3, 0.9);

        Eigen::VectorXd x = Eigen::VectorXd::LinSpaced(dim, 0.2, 0.9);
        Eigen::VectorXd y = Eigen::VectorXd::LinSpaced(dim, -0.4, 0.3);

        // Diagonal at zero lag equals total variance * I.
        EXPECT_LT(
            (k_lame.block(x, x) - 2.1 * Eigen::MatrixXd::Identity(dim, dim))
                .norm(),
            1e-13);

        // Every column of K_df has zero divergence: sum_i d/dx_i K_df(x, y)_{i,
        // j} == 0.
        for (int col = 0; col < dim; ++col) {
            double div = 0.0;
            for (int axis = 0; axis < dim; ++axis) {
                Eigen::VectorXd xp = x, xm = x;
                xp[axis] += eps;
                xm[axis] -= eps;
                div += (k_df.block(xp, y)(axis, col) -
                        k_df.block(xm, y)(axis, col)) /
                       (2.0 * eps);
            }
            EXPECT_NEAR(div, 0.0, 1e-8);
        }

        // Every column of K_cf has zero curl: d_a K_{b,j} - d_b K_{a,j} == 0.
        for (int col = 0; col < dim; ++col) {
            for (int a = 0; a < dim; ++a) {
                for (int b = a + 1; b < dim; ++b) {
                    Eigen::VectorXd xa_p = x, xa_m = x, xb_p = x, xb_m = x;
                    xa_p[a] += eps;
                    xa_m[a] -= eps;
                    xb_p[b] += eps;
                    xb_m[b] -= eps;
                    const double d_a_b = (k_cf.block(xa_p, y)(b, col) -
                                          k_cf.block(xa_m, y)(b, col)) /
                                         (2.0 * eps);
                    const double d_b_a = (k_cf.block(xb_p, y)(a, col) -
                                          k_cf.block(xb_m, y)(a, col)) /
                                         (2.0 * eps);
                    EXPECT_NEAR(d_a_b - d_b_a, 0.0, 1e-8);
                }
            }
        }

        // Block Gram matrix across points is SPD.
        Eigen::MatrixXd pts(6, dim);
        for (int i = 0; i < 6; ++i) {
            for (int a = 0; a < dim; ++a) {
                pts(i, a) = std::sin(0.7 * (i + 1) + 1.1 * a);
            }
        }
        const Eigen::MatrixXd G = k_lame.matrix(pts, pts);
        EXPECT_LT((G - G.transpose()).norm(), 1e-13);
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> es(G);
        EXPECT_GT(es.eigenvalues().minCoeff(), 0.0);
    }
}

TEST(SpectralApproximations, OrthogonalSpectralFeaturesMatchExactKernels)
{
    Eigen::MatrixXd X(10, 3);
    for (int i = 0; i < 10; ++i) {
        X(i, 0) = 0.2 * i - 0.9;
        X(i, 1) = std::cos(0.3 * i);
        X(i, 2) = std::sin(0.5 * i);
    }
    const Eigen::VectorXd ls = Eigen::VectorXd::Constant(3, 1.4);

    // Zero-lag exact identity + accurate off-diagonal kernel approximation.
    auto checkKind = [&](gpr::bo::SpectralKernelKind kind, auto exact_radial) {
        const gpr::bo::OrthogonalSpectralFeatures orff(3, 1024, kind, ls, 1.7,
                                                       2.0, 42);
        const Eigen::MatrixXd K_hat = orff.approximateKernel(X, X);
        const auto exact_k = gpr::bo::stationaryKernel(
            gpr::bo::ScaledEuclideanDistance(ls), exact_radial);
        Eigen::MatrixXd K_exact(10, 10);
        for (int i = 0; i < 10; ++i) {
            EXPECT_NEAR(K_hat(i, i), 1.7, 1e-12);
            for (int j = 0; j < 10; ++j) {
                K_exact(i, j) = exact_k.covariance(X.row(i), X.row(j));
            }
        }
        const double rel_err = (K_hat - K_exact).norm() / K_exact.norm();
        EXPECT_LT(rel_err, 0.05);
    };

    checkKind(gpr::bo::SpectralKernelKind::SquaredExponential,
              gpr::bo::SquaredExponential(1.7));
    checkKind(gpr::bo::SpectralKernelKind::Matern32, gpr::bo::Matern32(1.7));
    checkKind(gpr::bo::SpectralKernelKind::Matern52, gpr::bo::Matern52(1.7));
    checkKind(gpr::bo::SpectralKernelKind::RationalQuadratic,
              gpr::bo::RationalQuadratic(1.7, 2.0));
}

TEST(SpectralApproximations, PivotedNystromApproximatesAnalyticRationalMap)
{
    // Rational analytic map mimicking u(theta) = A(theta)^{-1} f(theta).
    const int n = 60;
    Eigen::MatrixXd X(n, 3);
    Eigen::MatrixXd Y(n, 2);
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> uni(-0.5, 0.5);
    for (int i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d)
            X(i, d) = uni(rng);
        const double r2 = X.row(i).squaredNorm();
        Y(i, 0) = (1.0 + 0.4 * X(i, 0) - 0.3 * X(i, 1)) / (1.0 + 0.5 * r2);
        Y(i, 1) = (0.5 * X(i, 2) + 0.2 * X(i, 0) * X(i, 1)) / (1.2 + 0.4 * r2);
    }

    // 1. SquaredExponential exhibits super-exponential spectral decay -> rank <
    // n.
    const auto se_kernel = gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(3, 1.5)),
        gpr::bo::SquaredExponential(1.0));
    gpr::bo::PivotedNystromGP nys_se(se_kernel, 1e-8, 45, 1e-9);
    ASSERT_TRUE(nys_se.fit(X, Y));
    EXPECT_LT(nys_se.rank(), n);
    EXPECT_LT(nys_se.residualTraceRatio(), 1e-7);

    // 2. RationalQuadratic with target centering.
    const auto rq_kernel = gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(3, 1.5)),
        gpr::bo::RationalQuadratic(1.0, 2.0));
    gpr::bo::PivotedNystromGP nys_rq(rq_kernel, 1e-8, 45, 1e-9);
    ASSERT_TRUE(nys_rq.fit(X, Y));
    EXPECT_LT(nys_rq.rank(), n);
    EXPECT_LT(nys_rq.residualTraceRatio(), 1e-5);

    // Compare PivotedNystromGP directly against exact full
    // ScalarGaussianProcess (same centered targets, same noise_variance = 1e-8)
    // and ground truth.
    const double y0_mean = Y.col(0).mean();
    gpr::bo::ScalarGaussianProcess exact_se0(se_kernel);
    exact_se0.setConditionNumberLimit(1e12);
    ASSERT_TRUE(exact_se0.fit(X, (Y.col(0).array() - y0_mean).matrix(), 1e-8));

    Eigen::MatrixXd Xtest(5, 3);
    for (int i = 0; i < 5; ++i) {
        for (int d = 0; d < 3; ++d)
            Xtest(i, d) = 0.5 * uni(rng);
    }
    Eigen::MatrixXd pred_se, pred_rq;
    Eigen::VectorXd var_se, var_rq;
    nys_se.predict(Xtest, pred_se, &var_se);
    nys_rq.predict(Xtest, pred_rq, &var_rq);
    for (int i = 0; i < 5; ++i) {
        const double r2 = Xtest.row(i).squaredNorm();
        const double y0 =
            (1.0 + 0.4 * Xtest(i, 0) - 0.3 * Xtest(i, 1)) / (1.0 + 0.5 * r2);
        const double y1 =
            (0.5 * Xtest(i, 2) + 0.2 * Xtest(i, 0) * Xtest(i, 1)) /
            (1.2 + 0.4 * r2);
        double exact_mu = 0.0, exact_sd = 0.0;
        exact_se0.predict(Xtest.row(i).transpose(), exact_mu, exact_sd);
        EXPECT_NEAR(pred_se(i, 0), exact_mu + y0_mean, 1e-4);
        EXPECT_NEAR(pred_se(i, 0), y0, 1e-3);
        EXPECT_NEAR(pred_se(i, 1), y1, 1e-3);
        EXPECT_NEAR(pred_rq(i, 0), y0, 1e-3);
        EXPECT_NEAR(pred_rq(i, 1), y1, 1e-3);
        EXPECT_GE(var_se[i], 0.0);
        EXPECT_GE(var_rq[i], 0.0);
    }
}

TEST(KroneckerSpdeField, MatchesDenseAlgebraAcrossFvmGllAndBSplines)
{
    const std::vector<double> b1 = {0.0, 0.2, 0.5, 0.9, 1.4, 2.0};
    const std::vector<double> b2 = {0.0, 0.3, 0.6, 1.0};
    const std::vector<double> b3 = {0.0, 0.5, 1.0};
    const double kappa = std::sqrt(3.7);
    const double tau = 1.3;

    auto verify = [&](const std::vector<gpr::bo::AxisOperators1D>& axes,
                      int alpha) {
        const gpr::bo::KroneckerSpdeField spde(axes, kappa, alpha, tau);
        const Eigen::MatrixXd Q = denseSpdePrecision(axes, kappa, alpha, tau);
        const Eigen::Index N = spde.size();
        ASSERT_EQ(Q.rows(), N);

        std::mt19937_64 rng(123);
        std::normal_distribution<double> normal(0.0, 1.0);
        Eigen::VectorXd b(N);
        for (Eigen::Index i = 0; i < N; ++i)
            b[i] = normal(rng);

        // 1. Prior solve Q^{-1} b
        const Eigen::VectorXd sol = spde.solvePrior(b);
        const Eigen::VectorXd ref = Q.ldlt().solve(b);
        EXPECT_LT((sol - ref).norm() / ref.norm(), 1e-10);

        // 2. Precision action Q b
        const Eigen::VectorXd qb = spde.applyPrecision(b);
        const Eigen::VectorXd qb_ref = Q * b;
        EXPECT_LT((qb - qb_ref).norm() / qb_ref.norm(), 1e-10);

        // 3. Log-determinant
        Eigen::LLT<Eigen::MatrixXd> q_llt(Q);
        ASSERT_EQ(q_llt.info(), Eigen::Success);
        const double ld_ref =
            2.0 * q_llt.matrixLLT().diagonal().array().log().sum();
        EXPECT_NEAR(spde.logDeterminant(), ld_ref, 1e-9 * std::abs(ld_ref));

        // 4. Marginal variances diag(Q^{-1})
        const Eigen::VectorXd diag = spde.marginalVariances();
        const Eigen::VectorXd diag_ref =
            q_llt.solve(Eigen::MatrixXd::Identity(N, N)).diagonal();
        EXPECT_LT((diag - diag_ref).cwiseAbs().maxCoeff() / diag_ref.maxCoeff(),
                  1e-10);

        // 5. Matrix-free PCG posterior mean vs dense posterior
        std::vector<Eigen::Index> obs_idx = {0, N / 3, (2 * N) / 3, N - 1};
        Eigen::VectorXd y_obs(obs_idx.size());
        for (std::size_t k = 0; k < obs_idx.size(); ++k) {
            y_obs[static_cast<Eigen::Index>(k)] =
                0.5 * static_cast<double>(k) - 0.3;
        }
        const double noise = 0.05;
        int iters = 0;
        const Eigen::VectorXd mu =
            spde.posteriorMean(obs_idx, y_obs, noise, 1e-12, 200, &iters);

        Eigen::MatrixXd H = Q;
        Eigen::VectorXd rhs = Eigen::VectorXd::Zero(N);
        for (std::size_t k = 0; k < obs_idx.size(); ++k) {
            H(obs_idx[k], obs_idx[k]) += 1.0 / noise;
            rhs[obs_idx[k]] += y_obs[static_cast<Eigen::Index>(k)] / noise;
        }
        const Eigen::VectorXd mu_ref = H.ldlt().solve(rhs);
        EXPECT_LT((mu - mu_ref).norm() / mu_ref.norm(), 1e-9);
        EXPECT_GT(iters, 0);
    };

    // 1D & 2D Finite Volume (FVM)
    verify({gpr::bo::buildFvm1D(b1)}, 2);
    verify({gpr::bo::buildFvm1D(b1),
            gpr::bo::buildFvm1D(b2, gpr::bo::AxisBoundaryCondition::Dirichlet,
                                gpr::bo::AxisBoundaryCondition::Neumann)},
           2);

    // 1D & 2D featom-style Gauss-Lobatto Spectral Elements (GLL-SEM)
    verify({gpr::bo::buildLobattoSpectralElement1D(b2, 3)}, 2);
    verify({gpr::bo::buildLobattoSpectralElement1D(b2, 2),
            gpr::bo::buildLobattoSpectralElement1D(
                b3, 2, gpr::bo::AxisBoundaryCondition::Dirichlet,
                gpr::bo::AxisBoundaryCondition::Dirichlet)},
           2);

    // 2D & 3D IGA Clamped B-Splines + mixed FVM x B-Spline
    verify({gpr::bo::buildBSpline1D(b1, 2), gpr::bo::buildBSpline1D(b2, 2)}, 2);
    verify({gpr::bo::buildBSpline1D(b2, 1), gpr::bo::buildFvm1D(b2),
            gpr::bo::buildLobattoSpectralElement1D(b3, 1)},
           2);

    // 1D continuum Matern-3/2 interior variance limit: 1 / (4 kappa^3 tau^2) =
    // 0.03125
    std::vector<double> fine(101);
    for (int i = 0; i <= 100; ++i)
        fine[static_cast<std::size_t>(i)] = 0.1 * i;
    const gpr::bo::KroneckerSpdeField fvm_fine({gpr::bo::buildFvm1D(fine)}, 2.0,
                                               2.0, 1.0);
    const gpr::bo::KroneckerSpdeField gll_fine(
        {gpr::bo::buildLobattoSpectralElement1D(fine, 2)}, 2.0, 2.0, 1.0);
    EXPECT_NEAR(fvm_fine.marginalVariances()[50], 0.03125, 3e-4);
    EXPECT_NEAR(gll_fine.marginalVariances()[100], 0.03125, 1e-4);
}

TEST(MultiOutputPodGp, SharedFactorMatchesScalarGpAndAutoBmaSelectsWell)
{
    Eigen::MatrixXd P(12, 2);
    Eigen::MatrixXd Y(12, 3);
    for (int i = 0; i < 12; ++i) {
        const double t = -1.0 + 2.0 * i / 11.0;
        P(i, 0) = t;
        P(i, 1) = 0.5 * t * t - 0.2;
        Y(i, 0) = 1.2 + 2.5 * P(i, 0) - 0.8 * P(i, 1);
        Y(i, 1) =
            -0.3 + 0.7 * P(i, 0) + 1.1 * P(i, 1) + 0.05 * std::sin(2.0 * t);
        Y(i, 2) = 1.0 / (1.5 + 0.4 * P.row(i).squaredNorm());
    }
    Eigen::RowVectorXd q(2);
    q << 0.35, -0.05;

    // Verify single-factorization Kriging matches ScalarGaussianProcess per
    // column.
    gpr::bo::SharedFactorPrediction pred;
    ASSERT_TRUE(gpr::bo::SharedFactorKriging::predictFixed(
        gpr::bo::ContinuumKernelFamily::Matern52, 1.5, 1.0, P, q, Y, 1e-10,
        pred));
    const auto k = gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(1, 1.5)),
        gpr::bo::Matern52(1.0));
    for (int col = 0; col < 3; ++col) {
        gpr::bo::ScalarGaussianProcess gp(k);
        if (pred.used_affine_basis) {
            gp.setMeanBasis([](const Eigen::Ref<const Eigen::VectorXd>& pt) {
                Eigen::VectorXd b(pt.size() + 1);
                b[0] = 1.0;
                b.tail(pt.size()) = pt;
                return b;
            });
        } else {
            gp.setUsePriorMean(true);
        }
        ASSERT_TRUE(gp.fit(P, Y.col(col), 1e-10));
        double mu_ref = 0.0, sd_ref = 0.0;
        gp.predict(q.transpose(), mu_ref, sd_ref);
        const double mu_shared = pred.weights.dot(Y.col(col));
        EXPECT_NEAR(mu_shared, mu_ref, 1e-8);
    }

    // Verify AutoBMA runs cleanly and achieves high accuracy.
    gpr::bo::SharedFactorPrediction bma;
    ASSERT_TRUE(gpr::bo::SharedFactorKriging::fitAutoBMA(P, q, Y, 1e-10, bma));
    const double pred0 = bma.weights.dot(Y.col(0));
    EXPECT_NEAR(pred0, 1.2 + 2.5 * q[0] - 0.8 * q[1], 1e-4);

    // Structured mesh descriptor sanity (translation invariance of volumes &
    // cov).
    std::array<std::vector<double>, 3> X0, Xshift;
    for (int c = 0; c < 3; ++c) {
        X0[c].resize(8);
        Xshift[c].resize(8);
    }
    for (int k = 0; k < 2; ++k)
        for (int j = 0; j < 2; ++j)
            for (int i = 0; i < 2; ++i) {
                const std::size_t r =
                    static_cast<std::size_t>(i + 2 * (j + 2 * k));
                X0[0][r] = i;
                X0[1][r] = j;
                X0[2][r] = k;
                Xshift[0][r] = i + 3.0;
                Xshift[1][r] = j - 2.0;
                Xshift[2][r] = k + 5.0;
            }
    const Eigen::VectorXd d0 = gpr::bo::structuredMeshDescriptor(X0, {2, 2, 2});
    const Eigen::VectorXd ds =
        gpr::bo::structuredMeshDescriptor(Xshift, {2, 2, 2});
    EXPECT_EQ(d0.size(), 19);
    EXPECT_NEAR(d0[12], 1.0, 1e-12);  // unit cube volume
    EXPECT_NEAR(d0[12], ds[12], 1e-12);
    EXPECT_LT((d0.segment<6>(3) - ds.segment<6>(3)).norm(), 1e-12);
}
