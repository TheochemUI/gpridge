// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <cmath>
#include <random>
#include <vector>

#include "gpr/bo/ComposableKernel.h"
#include "gpr/bo/ScalarGaussianProcess.h"
#include "gpr/bo/SparseApproximations.h"
#include "gpr/bo/StationaryKernel.h"
#include "gpr/bo/TensorTrain.h"

TEST(TensorTrain, TtSvdErrorBoundNormInnerProductAndContraction)
{
    // Smooth 4D tensor T(k, x, y, z) = 1 / (1.5 + 0.3 k + 0.5 x^2 + 0.4 y^2 +
    // 0.6 z^2) mimicking a parameter-dependent 3D elliptic PDE field.
    const std::vector<Eigen::Index> dims = {12, 8, 8, 8};
    const Eigen::Index total = 12 * 8 * 8 * 8;
    Eigen::VectorXd flat(total);
    Eigen::Index pos = 0;
    for (int k = 0; k < 12; ++k) {
        const double tk = static_cast<double>(k) / 11.0;
        for (int ix = 0; ix < 8; ++ix) {
            const double x = static_cast<double>(ix) / 7.0;
            for (int iy = 0; iy < 8; ++iy) {
                const double y = static_cast<double>(iy) / 7.0;
                for (int iz = 0; iz < 8; ++iz) {
                    const double z = static_cast<double>(iz) / 7.0;
                    flat[pos++] = 1.0 / (1.5 + 0.3 * tk + 0.5 * x * x +
                                         0.4 * y * y + 0.6 * z * z);
                }
            }
        }
    }

    const double tol = 1e-7;
    const auto tt = gpr::bo::TensorTrain::ttSvd(flat, dims, tol);
    const Eigen::VectorXd rec = tt.toDense();
    const double rel_err = (flat - rec).norm() / flat.norm();
    EXPECT_LE(rel_err, tol);
    EXPECT_GT(tt.compressionRatio(), 5.0);

    // Exact TT Frobenius norm & inner product without dense expansion.
    EXPECT_NEAR(tt.frobeniusNorm(), rec.norm(), 1e-10 * rec.norm());
    const auto tt2 = gpr::bo::TensorTrain::ttSvd(flat, dims, 1e-4);
    EXPECT_NEAR(tt.innerProduct(tt2), rec.dot(tt2.toDense()),
                1e-9 * std::abs(rec.dot(tt2.toDense())));

    // Mode-0 contraction matches explicit dense weighted sum across snapshots.
    Eigen::VectorXd w = Eigen::VectorXd::LinSpaced(12, -0.5, 0.7);
    const Eigen::VectorXd contracted = tt.contractFirstMode(w);
    Eigen::Map<const gpr::bo::RowMatrixXd> rec_mat(rec.data(), 12, 8 * 8 * 8);
    const Eigen::VectorXd ref = (w.transpose() * rec_mat).transpose();
    EXPECT_LT((contracted - ref).norm() / ref.norm(), 1e-12);

    // Point evaluation matches dense entry.
    EXPECT_NEAR(tt.eval({5, 3, 6, 2}), flat[((5 * 8 + 3) * 8 + 6) * 8 + 2],
                1e-6);
}

TEST(TensorTrain, TtCrossApproximatesBlackBox4DRationalPdeTensor)
{
    const std::vector<Eigen::Index> dims = {9, 9, 9, 9};
    auto eval_fn = [](const std::vector<Eigen::Index>& idx) -> double {
        const double x0 = static_cast<double>(idx[0]) / 8.0;
        const double x1 = static_cast<double>(idx[1]) / 8.0;
        const double x2 = static_cast<double>(idx[2]) / 8.0;
        const double x3 = static_cast<double>(idx[3]) / 8.0;
        return (1.0 + 0.4 * x0 * x1 - 0.3 * x2 * x3) /
               (1.2 + 0.3 * x0 + 0.25 * x1 + 0.2 * x2 + 0.35 * x3);
    };

    std::size_t evals = 0;
    const auto tt =
        gpr::bo::TensorTrain::ttCross(eval_fn, dims, /*rank=*/5,
                                      /*max_sweeps=*/6, 1e-7, 42, &evals);
    // Evaluates far fewer entries than full 9^4 = 6,561 grid (actually checks
    // accuracy on held-out entries).
    EXPECT_GT(evals, 0u);
    std::mt19937_64 rng(99);
    double err2 = 0.0, ref2 = 0.0;
    for (int t = 0; t < 50; ++t) {
        std::vector<Eigen::Index> idx(4);
        for (int k = 0; k < 4; ++k)
            idx[k] = static_cast<Eigen::Index>(rng() % 9);
        const double truth = eval_fn(idx);
        const double pred = tt.eval(idx);
        err2 += (pred - truth) * (pred - truth);
        ref2 += truth * truth;
    }
    EXPECT_LT(std::sqrt(err2 / ref2), 1e-4);
}

TEST(TensorTrain, TensorTrainGprPredicts3DParametricFieldWithCompression)
{
    const Eigen::Index K = 16;
    const Eigen::Index nx = 8, ny = 8, nz = 8;
    const Eigen::Index n_spatial = nx * ny * nz;
    Eigen::MatrixXd P(K, 2);
    gpr::bo::RowMatrixXd U(K, n_spatial);

    auto fieldAt = [&](double t0, double t1) {
        Eigen::VectorXd f(n_spatial);
        Eigen::Index pos = 0;
        for (Eigen::Index ix = 0; ix < nx; ++ix) {
            const double x = static_cast<double>(ix) / (nx - 1);
            for (Eigen::Index iy = 0; iy < ny; ++iy) {
                const double y = static_cast<double>(iy) / (ny - 1);
                for (Eigen::Index iz = 0; iz < nz; ++iz) {
                    const double z = static_cast<double>(iz) / (nz - 1);
                    f[pos++] = (x * (1.0 + 0.5 * t0 + 0.2 * t0 * t0) +
                                y * z * (0.4 - 0.3 * t1)) /
                               (1.0 + 0.15 * t0 * x + 0.1 * t1 * y);
                }
            }
        }
        return f;
    };

    for (Eigen::Index k = 0; k < K; ++k) {
        const double a = -0.5 + static_cast<double>(k) / 15.0;
        const double b = 0.4 * std::sin(0.5 * k);
        P(k, 0) = a;
        P(k, 1) = b;
        U.row(k) = fieldAt(a, b).transpose();
    }

    gpr::bo::TensorTrainGPR ttgpr(gpr::bo::ContinuumKernelFamily::Poly2PlusSE,
                                  1e-7, 12, 1e-10);
    ASSERT_TRUE(ttgpr.fit(P, U, {nx, ny, nz}));
    EXPECT_GT(ttgpr.compressionRatio(), 3.0);

    Eigen::RowVectorXd q(2);
    q << 0.12, -0.15;
    Eigen::VectorXd pred;
    double var = 0.0;
    ASSERT_TRUE(ttgpr.predict(q, pred, &var));
    const Eigen::VectorXd truth = fieldAt(q[0], q[1]);
    EXPECT_LT((pred - truth).norm() / truth.norm(), 1e-3);
    EXPECT_GE(var, 0.0);
}

TEST(SparseApproximations, SparseWendlandMatchesExactDenseGp)
{
    const Eigen::Index n = 40;
    Eigen::MatrixXd X(n, 2);
    Eigen::VectorXd y(n);
    std::mt19937_64 rng(11);
    std::uniform_real_distribution<double> uni(0.0, 2.0);
    for (Eigen::Index i = 0; i < n; ++i) {
        X(i, 0) = uni(rng);
        X(i, 1) = uni(rng);
        y[i] = std::sin(X(i, 0)) * std::cos(X(i, 1)) + 0.3 * X(i, 0);
    }

    const double cutoff = 0.7;
    const double noise = 1e-6;
    gpr::bo::SparseWendlandGP sgp(cutoff, 1.5, noise,
                                  gpr::bo::WendlandOrder::C4);
    ASSERT_TRUE(sgp.fit(X, y));
    EXPECT_LT(sgp.density(), 0.7);

    // Exact dense reference using the same WendlandC4 radial and centered
    // targets.
    const double y_mean = y.mean();
    const auto dense_k = gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(2, cutoff)),
        gpr::bo::WendlandC4(1.5));
    gpr::bo::ScalarGaussianProcess exact_gp(dense_k);
    exact_gp.setConditionNumberLimit(1e12);
    ASSERT_TRUE(exact_gp.fit(X, (y.array() - y_mean).matrix(), noise));

    Eigen::MatrixXd Xtest(5, 2);
    for (int i = 0; i < 5; ++i) {
        Xtest(i, 0) = uni(rng);
        Xtest(i, 1) = uni(rng);
    }
    Eigen::VectorXd s_mu, s_sd;
    sgp.predict(Xtest, s_mu, &s_sd);
    for (int i = 0; i < 5; ++i) {
        double d_mu = 0.0, d_sd = 0.0;
        exact_gp.predict(Xtest.row(i).transpose(), d_mu, d_sd);
        EXPECT_NEAR(s_mu[i], d_mu + y_mean, 1e-9);
        EXPECT_NEAR(s_sd[i], d_sd, 1e-9);
    }
}

TEST(SparseApproximations, ScaledVecchiaIsExactAtFullConditioningAndFastSparse)
{
    const Eigen::Index n = 25;
    Eigen::MatrixXd X(n, 3);
    Eigen::VectorXd y(n);
    std::mt19937_64 rng(23);
    std::uniform_real_distribution<double> uni(-1.0, 1.0);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (int d = 0; d < 3; ++d)
            X(i, d) = uni(rng);
        y[i] = 1.0 / (1.5 + 0.5 * X.row(i).squaredNorm()) + 0.2 * X(i, 0);
    }

    const auto k = gpr::bo::stationaryKernel(
        gpr::bo::ScaledEuclideanDistance(Eigen::VectorXd::Constant(3, 1.2)),
        gpr::bo::Matern52(1.4));
    const double noise = 1e-4;

    // 1. Exactness when max_neighbors >= n - 1.
    gpr::bo::ScaledVecchiaGP vec_exact(k, noise, /*max_neighbors=*/n,
                                       /*use_maximin_ordering=*/false);
    ASSERT_TRUE(vec_exact.fit(X, y));

    gpr::bo::ScalarGaussianProcess dense_gp(k);
    dense_gp.setConditionNumberLimit(1e12);
    ASSERT_TRUE(dense_gp.fit(X, y, noise));
    EXPECT_NEAR(vec_exact.logLikelihood(), dense_gp.logMarginalLikelihood(),
                1e-9);

    // Verify U * U^T == (K + noise*I)^{-1}.
    Eigen::MatrixXd K(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            K(i, j) = k.covariance(X.row(i), X.row(j));
        }
        K(i, i) += noise;
    }
    const Eigen::MatrixXd U = Eigen::MatrixXd(vec_exact.inverseCholesky());
    const Eigen::MatrixXd prec = U * U.transpose();
    EXPECT_LT((prec * K - Eigen::MatrixXd::Identity(n, n)).norm(), 1e-9);

    // 2. Sparse Vecchia (m = 15, maximin ordering) accurately approximates GP.
    gpr::bo::ScaledVecchiaGP vec_sparse(k, noise, /*max_neighbors=*/15,
                                        /*use_maximin_ordering=*/true);
    ASSERT_TRUE(vec_sparse.fit(X, y));
    EXPECT_LT(vec_sparse.factorNonZeros(), static_cast<std::size_t>(n * n));

    Eigen::MatrixXd Xtest(5, 3);
    for (int i = 0; i < 5; ++i) {
        for (int d = 0; d < 3; ++d)
            Xtest(i, d) = 0.5 * uni(rng);
    }
    Eigen::VectorXd mu_s, sd_s;
    vec_sparse.predict(Xtest, mu_s, &sd_s);
    for (int i = 0; i < 5; ++i) {
        double mu_d = 0.0, sd_d = 0.0;
        dense_gp.predict(Xtest.row(i).transpose(), mu_d, sd_d);
        EXPECT_NEAR(mu_s[i], mu_d, 2e-2);
        EXPECT_GT(sd_s[i], 0.0);
    }
}

TEST(SparseApproximations, KroneckerKissGpInterpolatesScattered2DField)
{
    const Eigen::Index n = 200;
    Eigen::MatrixXd X(n, 2);
    Eigen::VectorXd y(n);
    std::mt19937_64 rng(77);
    std::uniform_real_distribution<double> uni(0.0, 1.0);
    for (Eigen::Index i = 0; i < n; ++i) {
        X(i, 0) = uni(rng);
        X(i, 1) = uni(rng);
        y[i] = std::sin(2.5 * X(i, 0)) * std::cos(2.0 * X(i, 1));
    }

    gpr::bo::KroneckerKissGP kiss({16, 16}, gpr::bo::RadialKind::Matern52,
                                  Eigen::VectorXd::Constant(2, 0.45), 1.0,
                                  1e-4);
    int iters = 0;
    ASSERT_TRUE(kiss.fit(X, y, 1e-6, 250, &iters));
    EXPECT_GT(iters, 0);

    Eigen::MatrixXd Xtest(10, 2);
    Eigen::VectorXd ytest(10);
    for (int i = 0; i < 10; ++i) {
        Xtest(i, 0) = 0.1 + 0.8 * uni(rng);
        Xtest(i, 1) = 0.1 + 0.8 * uni(rng);
        ytest[i] = std::sin(2.5 * Xtest(i, 0)) * std::cos(2.0 * Xtest(i, 1));
    }
    const Eigen::VectorXd pred = kiss.predict(Xtest);
    const double rmse = std::sqrt((pred - ytest).squaredNorm() / 10.0);
    EXPECT_LT(rmse, 0.02);
}

TEST(SparseApproximations, SmolyakSparseGridConvergesOn4DAnalyticPdeMap)
{
    const Eigen::VectorXd lo = Eigen::VectorXd::Constant(4, -0.5);
    const Eigen::VectorXd hi = Eigen::VectorXd::Constant(4, 0.5);
    auto f = [](const Eigen::VectorXd& x) -> Eigen::Vector2d {
        const double denom =
            2.0 + 0.4 * x[0] - 0.3 * x[1] + 0.25 * x[2] - 0.35 * x[3];
        return {(1.0 + 0.5 * x[0] * x[2]) / denom,
                std::exp(0.3 * x[1] - 0.2 * x[3]) / denom};
    };

    gpr::bo::SmolyakSparseGrid sg2(4, 2, lo, hi);
    gpr::bo::SmolyakSparseGrid sg3(4, 3, lo, hi);
    gpr::bo::SmolyakSparseGrid sg4(4, 4, lo, hi);
    EXPECT_LT(sg4.numNodes(), sg4.fullTensorEquivalent());

    auto evalGrid = [&](gpr::bo::SmolyakSparseGrid& sg) {
        Eigen::MatrixXd Y(sg.numNodes(), 2);
        for (Eigen::Index i = 0; i < sg.numNodes(); ++i) {
            Y.row(i) = f(sg.nodes().row(i).transpose()).transpose();
        }
        sg.setValues(Y);
    };
    evalGrid(sg2);
    evalGrid(sg3);
    evalGrid(sg4);

    std::mt19937_64 rng(55);
    std::uniform_real_distribution<double> uni(-0.45, 0.45);
    double err2 = 0.0, err3 = 0.0, err4 = 0.0;
    for (int t = 0; t < 20; ++t) {
        Eigen::VectorXd q(4);
        for (int k = 0; k < 4; ++k)
            q[k] = uni(rng);
        const Eigen::Vector2d truth = f(q);
        err2 += (sg2.interpolate(q) - truth).squaredNorm();
        err3 += (sg3.interpolate(q) - truth).squaredNorm();
        err4 += (sg4.interpolate(q) - truth).squaredNorm();
    }
    EXPECT_LT(std::sqrt(err3 / 20.0), 2e-4);
    EXPECT_LT(std::sqrt(err4 / 20.0), 1e-5);
    EXPECT_LT(err4, err3);
    EXPECT_LT(err3, err2);
}
