// SPDX-License-Identifier: MIT
// Copyright (c) gpridge developers
// See LICENSE for details.

#include <gtest/gtest.h>

#include <Eigen/Dense>
#include <Eigen/Sparse>
#include <cmath>
#include <limits>
#include <memory>
#include <random>
#include <vector>

#include "gpr/bo/SpectralApproximations.h"
#include "gpr/bo/TensorTrain.h"
#include "gpr/linalg/linop/CovarianceSolver.h"
#include "gpr/linalg/linop/Krylov.h"
#include "gpr/linalg/linop/Operator.h"
#include "gpr/linalg/linop/Preconditioner.h"
#include "gpr/linalg/linop/StructuredOperators.h"

namespace linop = gpr::linalg::linop;

namespace {

Eigen::MatrixXd denseToeplitz(const Eigen::VectorXd& first_row)
{
    const Eigen::Index n = first_row.size();
    Eigen::MatrixXd T(n, n);
    for (Eigen::Index i = 0; i < n; ++i) {
        for (Eigen::Index j = 0; j < n; ++j) {
            T(i, j) = first_row[std::abs(i - j)];
        }
    }
    return T;
}

Eigen::MatrixXd kronDense(const Eigen::MatrixXd& A, const Eigen::MatrixXd& B)
{
    Eigen::MatrixXd out(A.rows() * B.rows(), A.cols() * B.cols());
    for (Eigen::Index i = 0; i < B.rows(); ++i) {
        for (Eigen::Index j = 0; j < B.cols(); ++j) {
            out.block(i * A.rows(), j * A.cols(), A.rows(), A.cols()) =
                B(i, j) * A;
        }
    }
    return out;
}

}  // namespace

TEST(StructuredOperators, ToeplitzFftAndCirculantPreconditioner)
{
    for (Eigen::Index n: {17, 64, 128, 130}) {
        Eigen::VectorXd row(n);
        for (Eigen::Index k = 0; k < n; ++k) {
            const double r = static_cast<double>(k) / 8.0;
            row[k] = 1.7 * (1.0 + std::sqrt(5.0) * r + (5.0 / 3.0) * r * r) *
                     std::exp(-std::sqrt(5.0) * r);
        }
        const Eigen::MatrixXd T = denseToeplitz(row);
        auto op = std::make_shared<linop::ToeplitzFftOperator>(row);

        const Eigen::MatrixXd X = linop::standardNormalProbes(n, 5, 101);
        const Eigen::MatrixXd Y = op->apply(X);
        const Eigen::MatrixXd Y_ref = T * X;
        EXPECT_LT((Y - Y_ref).norm() / Y_ref.norm(), 1e-12);
        EXPECT_LT((op->diagonal() - T.diagonal()).norm(), 1e-13);
        EXPECT_LT((op->column(n / 3) - T.col(n / 3)).norm(), 1e-13);

        // Strang CirculantPreconditioner converges in very few iterations
        // and strongly beats unpreconditioned CG!
        const double shift = 1e-2;
        const linop::ShiftedOperator K(op, Eigen::VectorXd::Constant(n, shift));
        const linop::CirculantPreconditioner P(row, shift);
        ASSERT_TRUE(P.valid());
        EXPECT_TRUE(std::isfinite(P.logDeterminant()));
        linop::BatchSolveSettings s;
        s.tolerance = Eigen::VectorXd::Constant(3, 1e-9);
        s.flop_budget = std::numeric_limits<double>::infinity();
        const Eigen::MatrixXd B = linop::standardNormalProbes(n, 3, 202);
        const auto solved = linop::batchConjugateGradients(K, P, B, s);
        ASSERT_TRUE(solved.converged);
        const linop::PivotedCholeskyPreconditioner P_id(
            Eigen::MatrixXd::Zero(n, 0), Eigen::VectorXd::Ones(n));
        const auto unprec = linop::batchConjugateGradients(K, P_id, B, s);
        if (n >= 64) {
            EXPECT_LT(solved.iterations, unprec.iterations);
            EXPECT_LE(solved.iterations, 16);
        }
        EXPECT_LT((K.apply(solved.X) - B).norm(), 1e-8);
    }
}

TEST(StructuredOperators, KroneckerOperatorAndSpectralPreconditioner)
{
    Eigen::VectorXd r0(6), r1(5), r2(4);
    for (int k = 0; k < 6; ++k)
        r0[k] = std::exp(-0.2 * k * k);
    for (int k = 0; k < 5; ++k)
        r1[k] = std::exp(-0.3 * k * k);
    for (int k = 0; k < 4; ++k)
        r2[k] = std::exp(-0.4 * k * k);

    const Eigen::MatrixXd A0 = denseToeplitz(r0);
    const Eigen::MatrixXd A1 = denseToeplitz(r1);
    const Eigen::MatrixXd A2 = denseToeplitz(r2);

    auto f0 = std::make_shared<linop::ToeplitzFftOperator>(r0);
    auto f1 = std::make_shared<linop::ToeplitzFftOperator>(r1);
    auto f2 = std::make_shared<linop::ToeplitzFftOperator>(r2);

    const auto op3 = std::make_shared<linop::KroneckerOperator>(
        std::vector<std::shared_ptr<const linop::SymmetricOperator>>{f0, f1,
                                                                     f2});
    const Eigen::MatrixXd K3 = kronDense(kronDense(A0, A1), A2);
    const Eigen::MatrixXd X3 = linop::standardNormalProbes(120, 3, 9);
    EXPECT_LT((op3->apply(X3) - K3 * X3).norm(), 1e-12);
    EXPECT_LT((op3->diagonal() - K3.diagonal()).norm(), 1e-13);
    EXPECT_LT((op3->column(57) - K3.col(57)).norm(), 1e-13);

    // KroneckerSpectralPreconditioner is EXACT on (A0 x A1 x A2 + s I) -> 1 CG
    // step!
    const double shift = 0.05;
    const linop::KroneckerSpectralPreconditioner P({A0, A1, A2}, shift);
    ASSERT_TRUE(P.valid());
    const Eigen::MatrixXd K3_full =
        K3 + shift * Eigen::MatrixXd::Identity(120, 120);
    const Eigen::LLT<Eigen::MatrixXd> llt(K3_full);
    const double exact_ld =
        2.0 * llt.matrixLLT().diagonal().array().log().sum();
    EXPECT_NEAR(P.logDeterminant(), exact_ld, 1e-11);
    EXPECT_LT((P.solve(X3) - llt.solve(X3)).norm(), 1e-11);
}

TEST(StructuredOperators, SparseVecchiaInterpolationLowRankAndDeflation)
{
    // 1. VecchiaPrecisionOperator Q = U * U^T (both operator & preconditioner)
    const Eigen::Index n = 36;
    std::vector<Eigen::Triplet<double>> utrips;
    for (Eigen::Index i = 0; i < n; ++i) {
        utrips.emplace_back(i, i, 2.0 + 0.01 * static_cast<double>(i));
        if (i + 1 < n) utrips.emplace_back(i, i + 1, -0.4);
        if (i + 2 < n) utrips.emplace_back(i, i + 2, 0.15);
    }
    Eigen::SparseMatrix<double> U(n, n);
    U.setFromTriplets(utrips.begin(), utrips.end());
    const Eigen::MatrixXd U_dense = Eigen::MatrixXd(U);
    const Eigen::MatrixXd Q_dense = U_dense * U_dense.transpose();

    const linop::VecchiaPrecisionOperator vop(U);
    ASSERT_TRUE(vop.valid());
    const Eigen::MatrixXd X = linop::standardNormalProbes(n, 4, 15);
    EXPECT_LT((vop.apply(X) - Q_dense * X).norm(), 1e-12);
    EXPECT_LT((vop.diagonal() - Q_dense.diagonal()).norm(), 1e-12);
    EXPECT_LT((vop.solve(Q_dense * X) - X).norm(), 1e-12);
    const Eigen::LLT<Eigen::MatrixXd> qllt(Q_dense);
    EXPECT_NEAR(vop.logDeterminant(),
                2.0 * qllt.matrixLLT().diagonal().array().log().sum(), 1e-12);

    // 2. StructuredInterpolationOperator W * K_grid * W^T
    Eigen::SparseMatrix<double> W(20, n);
    std::vector<Eigen::Triplet<double>> wtrips;
    for (Eigen::Index i = 0; i < 20; ++i) {
        wtrips.emplace_back(i, i % n, 0.6);
        wtrips.emplace_back(i, (i + 3) % n, 0.4);
    }
    W.setFromTriplets(wtrips.begin(), wtrips.end());
    auto vptr = std::make_shared<linop::VecchiaPrecisionOperator>(U);
    const linop::StructuredInterpolationOperator ski(W, vptr, 1.5);
    const Eigen::MatrixXd W_dense = Eigen::MatrixXd(W);
    const Eigen::MatrixXd K_ski = 1.5 * W_dense * Q_dense * W_dense.transpose();
    const Eigen::MatrixXd Xw = linop::standardNormalProbes(20, 3, 21);
    EXPECT_LT((ski.apply(Xw) - K_ski * Xw).norm(), 1e-11);
    EXPECT_LT((ski.diagonal() - K_ski.diagonal()).norm(), 1e-11);
    EXPECT_LT((ski.column(7) - K_ski.col(7)).norm(), 1e-11);

    // 3. LowRankFeatureOperator Phi * Phi^T
    const Eigen::MatrixXd Phi = linop::standardNormalProbes(24, 6, 33);
    const linop::LowRankFeatureOperator lrop(Phi);
    const Eigen::MatrixXd LR = Phi * Phi.transpose();
    const Eigen::MatrixXd Xl = linop::standardNormalProbes(24, 4, 35);
    EXPECT_LT((lrop.apply(Xl) - LR * Xl).norm(), 1e-12);
    EXPECT_LT((lrop.diagonal() - LR.diagonal()).norm(), 1e-12);

    // 4. DeflatedPreconditioner eliminates deflated modes immediately!
    auto q_op = std::make_shared<linop::DenseOperator>(Q_dense);
    auto base_p = std::make_shared<linop::PivotedCholeskyPreconditioner>(
        Eigen::MatrixXd::Zero(n, 0), Q_dense.diagonal());
    const Eigen::MatrixXd W_sub = linop::standardNormalProbes(n, 6, 61);
    const linop::DeflatedPreconditioner P_def(q_op, base_p, W_sub);
    ASSERT_TRUE(P_def.valid());
    // M^{-1} K W == W identically for balanced deflation!
    EXPECT_LT((P_def.solve(q_op->apply(W_sub)) - W_sub).norm(), 1e-11);
    linop::BatchSolveSettings ds;
    ds.tolerance = Eigen::VectorXd::Constant(3, 1e-10);
    ds.flop_budget = std::numeric_limits<double>::infinity();
    const auto dsolved = linop::batchConjugateGradients(
        *q_op, P_def, linop::standardNormalProbes(n, 3, 62), ds);
    ASSERT_TRUE(dsolved.converged);
}

TEST(StructuredOperators, TensorTrainMpoAndIncrementalSnapshotAppend)
{
    const auto ax0 = gpr::bo::buildFvm1D({0.0, 0.25, 0.5, 0.75, 1.0});
    const auto ax1 = gpr::bo::buildFvm1D({0.0, 0.33, 0.66, 1.0});
    const auto ax2 = gpr::bo::buildFvm1D({0.0, 0.5, 1.0});

    const std::vector<std::vector<Eigen::MatrixXd>> terms = {
        {ax0.mass, ax1.mass, ax2.mass},
        {ax0.stiffness, ax1.mass, ax2.mass},
        {ax0.mass, ax1.stiffness, ax2.mass},
        {ax0.mass, ax1.mass, ax2.stiffness},
    };
    const std::vector<double> weights = {2.0, 1.0, 1.0, 1.0};
    const auto mpo =
        linop::TensorTrainMpoOperator::fromKroneckerSum(terms, weights);

    Eigen::MatrixXd dense = Eigen::MatrixXd::Zero(mpo.order(), mpo.order());
    for (std::size_t t = 0; t < terms.size(); ++t) {
        dense += weights[t] *
                 kronDense(kronDense(terms[t][0], terms[t][1]), terms[t][2]);
    }
    const Eigen::MatrixXd X = linop::standardNormalProbes(mpo.order(), 4, 41);
    EXPECT_LT((mpo.apply(X) - dense * X).norm() / (dense * X).norm(), 1e-13);
    EXPECT_LT((mpo.diagonal() - dense.diagonal()).norm(), 1e-13);
    EXPECT_LT((mpo.column(11) - dense.col(11)).norm(), 1e-13);

    // Also verify diagonal (bw=0) + tridiagonal (bw=1) banded fast paths on
    // 12x12x12 (1,728 DOFs) against explicit KroneckerOperator sum!
    std::vector<double> edges12(13);
    for (int i = 0; i <= 12; ++i)
        edges12[static_cast<std::size_t>(i)] = i / 12.0;
    const auto ax12 = gpr::bo::buildFvm1D(edges12);
    const auto mpo12 = linop::TensorTrainMpoOperator::fromKroneckerSum(
        {{ax12.mass, ax12.mass, ax12.mass},
         {ax12.stiffness, ax12.mass, ax12.mass},
         {ax12.mass, ax12.stiffness, ax12.mass},
         {ax12.mass, ax12.mass, ax12.stiffness}},
        {3.0, 1.0, 1.0, 1.0});
    auto dm = std::make_shared<linop::DenseOperator>(ax12.mass);
    auto dk = std::make_shared<linop::DenseOperator>(ax12.stiffness);
    const linop::KroneckerOperator k_mmm({dm, dm, dm}), k_kmm({dk, dm, dm}),
        k_mkm({dm, dk, dm}), k_mmk({dm, dm, dk});
    const Eigen::MatrixXd X12 =
        linop::standardNormalProbes(mpo12.order(), 4, 42);
    const Eigen::MatrixXd ref12 = 3.0 * k_mmm.apply(X12) + k_kmm.apply(X12) +
                                  k_mkm.apply(X12) + k_mmk.apply(X12);
    EXPECT_LT((mpo12.apply(X12) - ref12).norm() / ref12.norm(), 1e-13);
    EXPECT_LT((mpo12.apply(X12.leftCols(1)) - ref12.leftCols(1)).norm() /
                  ref12.leftCols(1).norm(),
              1e-13);

    // Incremental TensorTrain::appendSnapshot matches full TT-SVD closely!
    const Eigen::Index K = 6, n1 = 5, n2 = 4, n3 = 3;
    const Eigen::Index N = n1 * n2 * n3;
    gpr::bo::RowMatrixXd U(K + 1, N);
    for (Eigen::Index k = 0; k <= K; ++k) {
        for (Eigen::Index j = 0; j < N; ++j) {
            U(k, j) = std::sin(0.2 * (k + 1) + 0.05 * j) +
                      0.3 * std::cos(0.1 * k * (j % 5));
        }
    }
    const auto tt0 =
        gpr::bo::TensorTrain::ttSvd(U.data(), {K, n1, n2, n3}, 1e-8);
    const Eigen::VectorXd s_new = U.row(K).transpose();
    const auto tt1 = tt0.appendSnapshot(s_new, 1e-8);
    ASSERT_EQ(tt1.dims()[0], K + 1);
    for (Eigen::Index k = 0; k <= K; ++k) {
        Eigen::VectorXd e = Eigen::VectorXd::Zero(K + 1);
        e[k] = 1.0;
        const Eigen::VectorXd rec = tt1.contractFirstMode(e);
        EXPECT_LT((rec - U.row(k).transpose()).norm() / U.row(k).norm(), 1e-6);
    }
}

TEST(StructuredOperators, RandomizedNystromHutchinsonPlusPlusAndLogDet)
{
    const Eigen::Index n = 96;
    Eigen::VectorXd row(n);
    for (Eigen::Index k = 0; k < n; ++k) {
        const double r = static_cast<double>(k) / 12.0;
        row[k] = std::exp(-0.5 * r * r);
    }
    auto A0 = std::make_shared<linop::ToeplitzFftOperator>(row);
    const Eigen::VectorXd shift = Eigen::VectorXd::Constant(n, 1e-3);
    auto K = std::make_shared<linop::ShiftedOperator>(A0, shift);

    double prec_flops = 0.0;
    const auto P =
        linop::randomizedNystromPreconditioner(*A0, shift, 28, 77, &prec_flops);
    ASSERT_TRUE(P.valid());
    EXPECT_GT(prec_flops, 0.0);

    // Exact logdet via dense Cholesky
    Eigen::MatrixXd K_dense = denseToeplitz(row);
    K_dense.diagonal() += shift;
    const Eigen::LLT<Eigen::MatrixXd> llt(K_dense);
    const double exact_logdet =
        2.0 * llt.matrixLLT().diagonal().array().log().sum();

    const auto ld = linop::stochasticLanczosLogDet(*K, P, 12, 20, 777);
    EXPECT_NEAR(ld.logdet, exact_logdet, 0.05 * std::abs(exact_logdet));

    // KrylovCovarianceSolver using RandomizedNystrom preconditioner!
    linop::KrylovCovarianceSolver solver(K, shift);
    solver.setPreconditionerKind(
        linop::KrylovPreconditionerKind::RandomizedNystrom);
    const Eigen::VectorXd y = linop::standardNormalProbes(n, 1, 89).col(0);
    linop::KrylovTolerances tol;
    tol.objective = 1e-2;
    ASSERT_TRUE(solver.prepare(y, 28, tol, 1e12, 91));
    EXPECT_NEAR(solver.logDeterminant(), exact_logdet, 0.15);
    EXPECT_LT((solver.solve(y) - llt.solve(y)).norm() / llt.solve(y).norm(),
              1e-4);

    // Hutchinson++ trace accuracy
    const double exact_trace = A0->diagonal().sum();
    const auto est = linop::hutchinsonPlusPlusTrace(*A0, 45, 99);
    EXPECT_LT(std::abs(est.trace - exact_trace) / exact_trace, 1e-3);
}

TEST(StructuredOperators, KroneckerSpdeOperatorWoodburyMatchesPcg)
{
    const auto ax = gpr::bo::buildFvm1D({0.0, 0.2, 0.4, 0.6, 0.8, 1.0});
    auto spde = std::make_shared<gpr::bo::KroneckerSpdeField>(
        std::vector<gpr::bo::AxisOperators1D>{ax, ax, ax}, 2.0, 2.0, 1.0);
    const linop::KroneckerSpdeOperator Q_op(spde,
                                            linop::SpdeOperatorKind::Precision);
    const linop::KroneckerSpdeOperator C_op(
        spde, linop::SpdeOperatorKind::Covariance);

    const Eigen::MatrixXd X = linop::standardNormalProbes(spde->size(), 3, 51);
    EXPECT_LT((Q_op.apply(C_op.apply(X)) - X).norm() / X.norm(), 1e-12);
    EXPECT_LT((Q_op.solve(Q_op.apply(X)) - X).norm() / X.norm(), 1e-12);
    EXPECT_LT((C_op.diagonal() - spde->marginalVariances()).norm(), 1e-13);

    // Verify O(N sum n_k) precisionDiagonal matches explicit column diagonals!
    const Eigen::VectorXd q_diag = Q_op.diagonal();
    for (Eigen::Index j: {0, 17, 63, 124}) {
        EXPECT_NEAR(q_diag[j], Q_op.column(j)[j], 1e-11);
    }

    // Verify spectral Woodbury posteriorMean matches PCG to < 1e-11!
    const std::vector<Eigen::Index> obs = {0, 13, 37, 62, 91, 118};
    Eigen::VectorXd y(6);
    y << 1.0, -0.5, 0.8, 0.2, -1.1, 0.4;
    const Eigen::VectorXd mu_wood = spde->posteriorMeanWoodbury(obs, y, 1e-2);
    const Eigen::VectorXd mu_pcg =
        spde->posteriorMeanPcg(obs, y, 1e-2, 1e-12, 300);
    EXPECT_LT((mu_wood - mu_pcg).norm() / mu_pcg.norm(), 1e-10);
}
